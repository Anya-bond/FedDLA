import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from recbole.model.layers import TransformerEncoder
from recbole.model.abstract_recommender import SequentialRecommender
from utils import Seq2BertBank


class VQRec_LLMCDCL(SequentialRecommender):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        # 加载EasyCDR相关参数
        self.mode = config['mode'] # easyCDR / local，是否进行跨域信息融合
        self.is_fuse_text_emb = config['is_fuse_text_emb'] # 是否融合文本嵌入
        self.CD_mode = config['CD_mode'] # 跨域信息的获取方式： Bert/ Qwen3-8B/ GPT4o
        self.cross_information_type = config['cross_information_type'] # 跨域信息的类型： seq_emb / plm_emb
        self.coarse_range_topk = config['coarse_range_topk'] # 跨域信息的topk原始候选集大小
        self.small_topk = config['SMALL_TOPK'] # 跨域信息的topk最终候选集大小
        self.easycdr_positive_topk = config['easycdr_positive_topk']
        self.hard_negative_topk = config['hard_negative_topk']
        self.cl_weight = config['cl_weight'] # 对比损失权重，并不是使用在easyCDR中，而是融合文本emb时使用的
        self.pretrain_mode = config['pretrain_mode'] # pretrain阶段使用的codebook 聚合方式，CL/FedAvg
        self.easycdr_weight = config['easycdr_weight'] # easycdr损失权重
        self.seqEmb_filename = config['seqEmb_filename'] # 跨域信息的seqEmb文件名
        
        # VQRec args
        self.code_dim = config['code_dim']
        self.code_cap = config['code_cap']
        self.pq_codes = dataset.pq_codes
        # self.neg_code = neg_code
        self.temperature = config['temperature']

        self.train_stage = config['train_stage']
        assert self.train_stage in [
            'pretrain', 'single_ft',
        ], f'Unknown train stage: [{self.train_stage}]'

        # load parameters info
        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.hidden_size = config['hidden_size']  # same as embedding_size
        self.inner_size = config['inner_size']  # the dimensionality in feed-forward layer
        self.hidden_dropout_prob = config['hidden_dropout_prob']
        self.attn_dropout_prob = config['attn_dropout_prob']
        self.hidden_act = config['hidden_act']
        self.layer_norm_eps = config['layer_norm_eps']
        self.id_dict = dataset.field2token_id['item_id']
        self.id_dict = self.reverse_dictionary(self.id_dict)
        if self.cross_information_type == "plm_emb" or self.is_fuse_text_emb:
            self.seq2bert = Seq2BertBank(config, self.id_dict)  # 用于将Seq转换为PLM Emb的class
        self.dataset = str(config['dataset'])
        self.pq_data = str(config['pq_data'])
        self.dataset_abbrev = self.dataset[0] # 取第一个数据集的首字母作为缩写
        self.dataset_abbrev_other = self.pq_data.replace(self.dataset_abbrev, '') # 取另一个数据集的首字母作为缩写
        self.plm_size = config['plm_size']

        self.initializer_range = config['initializer_range']
        self.loss_type = config['loss_type']

        # define layers and loss
        self.pq_code_embedding = nn.Embedding(
            self.code_dim * (1 + self.code_cap), self.hidden_size, padding_idx=0)  # 加1是留给pad的

        # SENet for PQ code embedding weighting
        self.senet = nn.Sequential(
            nn.Linear(self.code_dim, self.code_dim // 2),
            nn.ReLU(),
            nn.Linear(self.code_dim // 2, self.code_dim)
        )

        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps
        )
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        if self.train_stage == "pretrain" and self.pretrain_mode == "CL": # 预训练阶段使用对比损失进行跨域信息融合
            index_pretrain_dataset = config['index_pretrain_dataset']
            self.datasets_number = len(index_pretrain_dataset) - 1 
            # self.other_pq_code_user_embedding_list = [nn.Embedding(
            #     self.user_code_dim * (self.user_code_cap), self.hidden_size) for _ in range(self.datasets_number)]
            self.other_pq_code_embedding_list = [nn.Embedding(
                self.code_dim * (1 + self.code_cap), self.hidden_size, padding_idx=0) for _ in range(self.datasets_number)]
            self.other_come_here_projection_head_item = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(self.hidden_size, self.hidden_size),
                    nn.LeakyReLU(),
                    nn.Linear(self.hidden_size, self.hidden_size)
                ) for _ in range(self.datasets_number)
            ])
        else:
            self.other_pq_code_embedding_list = None
            self.other_pq_code_user_embedding_list = None


        if self.cross_information_type == "plm_emb" or self.is_fuse_text_emb:
            self.text_layer = nn.Sequential(
                nn.Linear(self.plm_size, self.hidden_size),
                nn.LeakyReLU(),
                nn.Linear(self.hidden_size, self.hidden_size)
            )
        if self.mode == "easyCDR" and self.train_stage == "single_ft": # easyCDR模式下，加载跨域信息
            if self.CD_mode == "Bert":
                assert self.small_topk == self.coarse_range_topk, "当CD_mode为Bert时，small_topk必须等于coarse_range_topk"
            print("Using easyCDR mode")
            file_path_seq2seq = os.path.join(
                config['data_path'][:-1].rstrip('/'),
                self.pq_data,
                self.mode,
                f'{self.pq_data}.{self.dataset_abbrev}_to_{self.dataset_abbrev_other}_top{self.small_topk}_{self.CD_mode}.pkl'
            )
            file_path_another_domain_seq2SeqEmb = os.path.join(
                config['data_path'][:-1].rstrip('/'),
                self.pq_data,
                self.mode,
                f'seq2seqEmb_{self.seqEmb_filename}_train_{self.dataset_abbrev_other}.pkl'
            )
            
            import pickle
            with open(file_path_another_domain_seq2SeqEmb, 'rb') as f:
                self.another_domain_seq2SeqEmb = pickle.load(f)
        
            self.seq2another_domain_top5_seq = {}
            with open(file_path_seq2seq, 'rb') as file:
                temp_dict = pickle.load(file)
            for i, (key, item) in enumerate(temp_dict.items()):
                self.seq2another_domain_top5_seq[self.strip_domain_prefix(key)] = [self.strip_domain_prefix(s) for s in item]

            if self.CD_mode != "Bert":  # 说明采用了LLM生成的序列，因此要加载剩余的。
                                        # e.g.Qwen3-8b生成的embTOPK=5，需要搭配TOPK=20的emb使用
                self.seq2another_domain_top20_seq = {}
                file_path_seq2seq_coarse = os.path.join(
                    config['data_path'][:-1].rstrip('/'),
                    self.pq_data,
                    self.mode,
                    f'{self.pq_data}.{self.dataset_abbrev}_to_{self.dataset_abbrev_other}_top{self.coarse_range_topk}_Bert.pkl'
                )
                with open(file_path_seq2seq_coarse, 'rb') as f:
                    temp_dict2 = pickle.load(f)
                for i, (key, item) in enumerate(temp_dict2.items()):
                    self.seq2another_domain_top20_seq[self.strip_domain_prefix(key)] = [self.strip_domain_prefix(s) for s in item]
            
                # assert set(self.seq2another_domain_top5_seq.keys()) == (set(self.seq2another_domain_top20_seq.keys())), "The keys of top5 and top20 dicts do not match!"
              
            self.another_domain_layer = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.LeakyReLU(),
                nn.Linear(self.hidden_size, self.hidden_size)
            )
        
        self.loss_fct = nn.CrossEntropyLoss()
        # parameters initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """ Initialize the weights """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
    
    def strip_domain_prefix(self, seq_str: str) -> str:

        _DOMAIN_PREFIX_RE = re.compile(r"\b[01]-")
        """
        输入:  '0-0 0-1 0-2'
        输出:  '0 1 2'
        """
        return _DOMAIN_PREFIX_RE.sub("", seq_str)

    def get_batch_list(self, batch_seqs, training=True):
        
        batch_list = []
        for s in batch_seqs:
            idx = (s != 0).nonzero(as_tuple=True)[0]
            lst = s[:idx[-1]+1].tolist()
            key = " ".join(str(self.id_dict[x]) for x in lst)
            batch_list.append(key)
        return batch_list
    
    def get_Emb_other_domain(self, item_seq):
        if self.cross_information_type == "plm_emb" :
            assert self.seq2bert is not None, "seq2bert is not initialized!" # 确保seq2bert已经初始化，这个class是用于将Seq转换为PLM Emb的
            # 但是这个分支还没有实现，只实现了seq_emb分支
        elif self.cross_information_type == "seq_emb":
            assert self.another_domain_seq2SeqEmb is not None, "another_domain_seq2SeqEmb is not initialized!"
            
        else:
            raise ValueError(f"Unknown cross_information_type: {self.cross_information_type}")
        
        batch_list = self.get_batch_list(item_seq, self.training)
        # 以下都是 cross_information_type == "seq_emb" 的处理逻辑
        assert self.seq2another_domain_top5_seq is not None, "seq2another_domain_top5_seq is not initialized!"
        if self.CD_mode != "Bert":  # 说明采用了LLM生成的序列，因此要加载剩余的。
            assert self.seq2another_domain_top20_seq is not None, "seq2another_domain_top20_seq is not initialized!"
            batch_embs_addition = []

        batch_size = len(batch_list)
        batch_embs = []
        for i in range(batch_size):
            seq_a = batch_list[i]
            top5_seqs_b = self.seq2another_domain_top5_seq.get(seq_a, [])

            if len(top5_seqs_b) == 0:
                stripped = self.strip_domain_prefix(seq_a)
                top5_seqs_b = self.seq2another_domain_top5_seq.get(stripped, [])
                if len(top5_seqs_b) > 0:
                    seq_a = stripped

            if len(top5_seqs_b) == 0:
                raise ValueError(f"No top5 sequences found for sequence: {repr(seq_a)}")
                
            loaded_top5_seqs_b = top5_seqs_b
            positive_topk = min(self.easycdr_positive_topk, len(loaded_top5_seqs_b))
            if positive_topk <= 0:
                raise ValueError(f"easycdr_positive_topk must be positive, got {self.easycdr_positive_topk}")
            top5_seqs_b = loaded_top5_seqs_b[:positive_topk]
            topk = len(top5_seqs_b)
            if self.CD_mode != "Bert":  # 说明采用了LLM生成的序列，因此要加载剩余的Top15。
                emb_additional_seqs = []
                top20_seqs_b = self.seq2another_domain_top20_seq.get(seq_a, [])

                if len(top20_seqs_b) == 0:
                    for k in self.seq2another_domain_top20_seq.keys():
                        print(f"Example key in seq2another_domain_top20_seq: {k}")
                        print(f"Warning: No top20 sequences found for sequence: {seq_a}")
                        raise ValueError(f"No top20 sequences found for sequence: {seq_a}")
                    
                # 提取top20中但不在LLM重排top5中的序列；即使正样本只取top1/top3，也不能把LLM top5剩余项当负例
                additional_seqs = [seq for seq in top20_seqs_b if seq not in loaded_top5_seqs_b]
                if len(additional_seqs) != (self.coarse_range_topk - self.small_topk):
                    raise ValueError(f"Expected {self.coarse_range_topk - self.small_topk} additional sequences, but got {len(additional_seqs)} for sequence: {seq_a}")
            
            emb_list = []
            for seq_b in top5_seqs_b:
                emb = self.another_domain_seq2SeqEmb.get(seq_b, None)
                if emb is not None:
                    emb_list.append(emb)

                else:
                    for k in list(self.another_domain_seq2SeqEmb.keys())[:10]:
                        print(f"Example key in another_domain_seq2SeqEmb: {k}")
                        print(f"Warning: No embedding found for sequence: {seq_b}")
                        raise ValueError(f"No embedding found for sequence: {seq_b}")
                    
            if len(emb_list) == topk:
                emb_array = np.array(emb_list)
                # 改进1：按排名加权，rank越靠前权重越高
                weights = np.array([1.0 / (i + 1) for i in range(len(emb_list))])
                weights = weights / weights.sum()
                mean_emb = np.average(emb_array, axis=0, weights=weights)

            else:
                raise ValueError(f"Expected {topk} embeddings, but got {len(emb_list)} for sequence: {seq_a}")

            batch_embs.append(mean_emb)
            # self.seq2final_emb[seq_a] = mean_emb

            if self.CD_mode != "Bert":  # 说明采用了LLM生成的序列，因此要加载剩余的。
                # 改进2：取top16-20作为hard negatives（BERT认为相关但LLM拒绝的，低置信度）
                emb_additional_seqs = []
                for seq_b in additional_seqs[10:10 + self.hard_negative_topk]:  # top16 onward
                    emb = self.another_domain_seq2SeqEmb.get(seq_b, None)
                    if emb is not None:
                        emb_additional_seqs.append(emb)
                    if len(emb_additional_seqs) >= self.hard_negative_topk:
                        break
                # 确保有指定数量hard negatives，不足的用zeros填充
                while len(emb_additional_seqs) < self.hard_negative_topk:
                    emb_additional_seqs.append(np.zeros(300, dtype=np.float32))
                emb_array_additional = np.array(emb_additional_seqs)
                batch_embs_addition.append(emb_array_additional)  # 放在循环内！


        if self.CD_mode != "Bert":  # 说明采用了LLM生成的序列，因此要加载剩余的。
            batch_embs_array_addition = np.array(batch_embs_addition, dtype=np.float32)
            batch_embs_array = np.array(batch_embs, dtype=np.float32)
            return batch_embs_array, batch_embs_array_addition
        else:
            batch_embs_array = np.array(batch_embs, dtype=np.float32)
            return batch_embs_array

    def init_seq2bert(self, seq2bert):
        self.seq2bert = seq2bert
        self.seq2bert.id_dict = self.id_dict
            
    def reverse_dictionary(self, d: dict):
        temp_dict = {}
        for k, v in d.items():
            if v == '[PAD]':
                continue
            try:
                temp_dict[v] = int(k[2:]) # int(k[2:])是因为k是'0-123'这种格式
            except ValueError:
                print(f"Warning: Key '{k}' with value '{v}' cannot be converted to int. Skipping.")
                continue
        return temp_dict
    
            
    def forward(self, item_seq, item_seq_len):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        #pq_code是(item_num, code_dim(32)), 其中每个dim的取值在[0, code_cap(256)]之间
        #若index为0，则表示padding
        pq_code_seq = self.pq_codes[item_seq]
        pq_code_emb = self.pq_code_embedding(pq_code_seq)  # [B, L, code_dim, H]
        code_weight = pq_code_emb.mean(dim=-1)  # [B, L, code_dim]
        code_weight = self.senet(code_weight)  # [B, L, code_dim]
        code_weight = F.sigmoid(code_weight)  # [B, L, code_dim]
        code_weight = 1 + code_weight  # [B, L, code_dim]
        code_weight = code_weight.unsqueeze(-1)  # [B, L, code_dim, 1]
        pq_code_emb = (pq_code_emb * code_weight).sum(dim=2)  # [B, L, H]
        input_emb = pq_code_emb + position_embedding
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        extended_attention_mask = self.get_attention_mask(item_seq)

        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        
        output = trm_output[-1]
        output = self.gather_indexes(output, item_seq_len - 1)
        if self.train_stage == "pretrain" and self.training and self.pretrain_mode == "CL":
            return output, pq_code_seq
        return output  # [B H],输出是个embedding

    def calculate_item_emb(self):
        pq_code_emb = self.pq_code_embedding(self.pq_codes)  # [N, code_dim, H]
        code_weight = pq_code_emb.mean(dim=-1)  # [N, code_dim]
        code_weight = self.senet(code_weight)  # [N, code_dim]
        code_weight = F.sigmoid(code_weight)  # [N, code_dim]
        code_weight = 1 + code_weight  # [N, code_dim] (residual-style weighting)
        code_weight = code_weight.unsqueeze(-1)  # [N, code_dim, 1]
        pq_code_emb = (pq_code_emb * code_weight).sum(dim=1)  # [N, H]
        return pq_code_emb


    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        #数据
        if self.train_stage == "pretrain" and self.training and self.pretrain_mode == "CL": 
            seq_output, pq_code_seq = self.forward(item_seq, item_seq_len)
        else:
            seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]
        test_item_emb = self.calculate_item_emb()#所有的item的32位code求平均
        
        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            test_item_emb = F.normalize(test_item_emb, dim=-1)
        
        logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
        
        if self.temperature > 0:
            logits /= self.temperature
        rec_loss = self.loss_fct(logits, pos_items)
        loss = rec_loss
        if self.train_stage == "pretrain" and self.cl_weight > 0 and self.pretrain_mode == "CL":
                assert self.other_pq_code_embedding_list is not None
                item_level_cross_cl = self.item_level_cross_domain_contrastive_loss(pq_code_seq) 
                loss += self.cl_weight * (item_level_cross_cl) 
        if self.is_fuse_text_emb:
            # 融合文本emb的对比损失
            text_emb = self.seq2bert.get_batch(item_seq)  # numpy array
            assert type(text_emb) == np.ndarray
            text_emb = torch.tensor(text_emb, dtype=torch.float32, device=item_seq.device)
            text_emb = self.text_layer(text_emb)
            text_emb = self.LayerNorm(text_emb)
            text_emb = self.dropout(text_emb)
            loss_cl = self.contrastive_loss_cosine(seq_output, text_emb)
            loss += self.cl_weight * loss_cl
        if self.train_stage == "single_ft" and self.mode == "easyCDR":
            if self.CD_mode != "Bert":
                # 正例加权 + hard negatives (top16-20)
                codes_emb, hard_negatives = self.get_Emb_other_domain(item_seq)
                codes_emb = torch.tensor(codes_emb, dtype=torch.float32, device=item_seq.device)  # [B, 300]
                hard_negatives = torch.tensor(hard_negatives, dtype=torch.float32, device=item_seq.device)  # [B, 5, 300]
                codes_emb = self.another_domain_layer(codes_emb)  # [B, 300]
                # Reshape hard_negatives to apply MLP: [B, 5, 300] -> [B*5, 300] -> [B*5, 300] -> [B, 5, 300]
                B, N, H = hard_negatives.shape
                hard_neg_embs = hard_negatives.view(B * N, H)
                hard_neg_embs = self.another_domain_layer(hard_neg_embs)
                hard_neg_embs = hard_neg_embs.view(B, N, H)
                codes_emb = self.LayerNorm(codes_emb)
                hard_neg_embs = self.LayerNorm(hard_neg_embs)
                codes_emb = self.dropout(codes_emb)
                hard_neg_embs = self.dropout(hard_neg_embs)
                loss_cl = self.contrastive_loss_with_inbatch_and_hardneg(seq_output, codes_emb, hard_neg_embs)
            else:
                codes_emb = self.get_Emb_other_domain(item_seq)
                assert type(codes_emb) == np.ndarray
                codes_emb = torch.tensor(codes_emb, dtype=torch.float32, device=item_seq.device)
                codes_emb = self.another_domain_layer(codes_emb)
                codes_emb = self.LayerNorm(codes_emb)
                codes_emb = self.dropout(codes_emb)
                loss_cl = self.contrastive_loss_cosine(seq_output, codes_emb)
                print(loss_cl.item())
            loss += self.easycdr_weight * loss_cl
        if self.train_stage == "pretrain" and self.cl_weight > 0 and self.pretrain_mode == "CL":
                return (loss, rec_loss, item_level_cross_cl)
        return loss
    
    def item_level_cross_domain_contrastive_loss(self, pq_code_seq):
        """
        方案1修正版：在 batch 内对 item SID 去重，再做跨域 CL。

        pq_code_seq: [B, L, M]，每个位置是一个 M 维 code（SID 的 code 组合）
        """
        # 有效位置：去掉 padding
        # 原来代码是 sum(dim=-1)，这里实际是 [B, L, M] -> [B, L]
        valid_mask = (pq_code_seq.sum(dim=-1) != 0)  # [B, L] bool
        flat_pq_code_seq = pq_code_seq[valid_mask]   # [N_valid, M]

        if flat_pq_code_seq.numel() == 0:
            # 一个有效 SID 都没有，直接返回 0
            return pq_code_seq.new_tensor(0.0)

        # ---- 关键：按 SID 去重 ----
        # 每一行 [M] 就是一个 SID 的 code 向量，按行去重
        # 这里不需要 return_inverse，所以只接一个返回值即可
        unique_codes = torch.unique(flat_pq_code_seq, dim=0)  # [N_unique, M]

        if unique_codes.size(0) <= 1:
            # 只有一个 SID，做 CL 没意义
            return pq_code_seq.new_tensor(0.0)

        # 从本域和其他域的 embedding 表中取出对应 SID 的 embedding
        # unique_codes: [N_unique, M] -> embedding: [N_unique, M, H] -> 平均 -> [N_unique, H]
        item_SID_this = self.pq_code_embedding(unique_codes).mean(dim=-2)  # [N_unique, H]
        item_SID_that = [
            other_embedding(unique_codes).mean(dim=-2)
            for other_embedding in self.other_pq_code_embedding_list
        ][0]  # [N_unique, H]
        item_SID_that = self.other_come_here_projection_head_item[0](item_SID_that)
        # item_SID_that = self.LayerNorm(item_SID_that)
        item_SID_that = self.dropout(item_SID_that)

        # 用你现有的对比损失
        item_level_cross_cl = self.contrastive_loss_cosine(item_SID_this, item_SID_that)
        return item_level_cross_cl

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.calculate_item_emb()
        
        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            test_items_emb = F.normalize(test_items_emb, dim=-1)
        
        scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))  # [B n_items]
        return scores
    

    def contrastive_loss_cosine(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        assert z1.shape == z2.shape and z1.dim() == 2
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        logits_12 = z1 @ z2.t() / self.temperature
        logits_21 = z2 @ z1.t() / self.temperature

        labels = torch.arange(z1.size(0), device=z1.device)

        loss_12 = F.cross_entropy(logits_12, labels)
        loss_21 = F.cross_entropy(logits_21, labels)

        return 0.5 * (loss_12 + loss_21)

    def contrastive_loss_with_inbatch_and_hardneg(self, seq_output, positive_emb, hard_neg_embs, mask_threshold=0.85, l2_coeff=0.01, ema_alpha=0.9):
        """in-batch CL + hard negatives + mask假负例 + 坍缩预防

        In-batch: seq_output[i] vs positive_emb[j] (j != i 时是负例)
        Hard negatives: top16 onward 作为额外负例，数量由 hard_negative_topk 控制
        Mask: 当 seq_output[i] 和 seq_output[j] 的正例emb相似度>threshold时，
              跳过 in_batch_sim[i,j] 的负loss（可能是假负例）
        坍缩预防: EMA正例 + L2正则化
        """
        B, H = seq_output.shape
        N = hard_neg_embs.shape[1]

        # ---- EMA正例（坍缩预防） ----
        if not hasattr(self, '_ema_positive_emb') or self._ema_positive_emb is None or \
                self._ema_positive_emb.shape[0] != positive_emb.shape[0]:
            # batch size变化时重置EMA
            self._ema_positive_emb = positive_emb.detach().clone()
        else:
            self._ema_positive_emb = ema_alpha * self._ema_positive_emb + (1 - ema_alpha) * positive_emb.detach()

        # 归一化
        seq_norm = F.normalize(seq_output, dim=1)           # [B, H]
        pos_norm = F.normalize(self._ema_positive_emb, dim=1) # [B, H]
        hard_norm = F.normalize(hard_neg_embs, dim=2)         # [B, N, H]

        # ---- 1. Mask假负例 ----
        # 计算正例emb相似度矩阵 [B, B]
        pos_emb_sim = pos_norm @ pos_norm.t()
        # 对角线设为0（不考虑自己）
        pos_emb_sim = pos_emb_sim - torch.eye(B, device=pos_emb_sim.device)
        # similarity > threshold 的位置标记为假负例
        fake_neg_mask = pos_emb_sim > mask_threshold  # [B, B]

        # ---- 2. In-batch similarity [B, B] ----
        in_batch_sim = seq_norm @ pos_norm.t() / self.temperature  # [B, B]
        # 假负例位置mask掉（设-log(eps)等价于忽略）
        in_batch_sim = in_batch_sim.masked_fill(fake_neg_mask, float('-inf'))

        # ---- 3. Hard negative similarity [B, N] ----
        hard_sim = F.cosine_similarity(seq_norm.unsqueeze(1), hard_norm, dim=2) / self.temperature  # [B, N]

        # ---- 4. 合并 logits [B, B+N] ----
        logits = torch.cat([in_batch_sim, hard_sim], dim=1)  # [B, B+N]

        # ---- 5. Label = 0 (对角线是正例) ----
        labels = torch.zeros(B, dtype=torch.long, device=seq_output.device)

        # ---- 6. 坍缩预防：L2正则化 ----
        l2_loss = (seq_output ** 2).mean()

        cl_loss = F.cross_entropy(logits, labels)
        return cl_loss + l2_coeff * l2_loss


def log(t, eps = 1e-6):
    return torch.log(t + eps)


def sample_gumbel(shape, device, dtype, eps=1e-6):
    u = torch.empty(shape, device=device, dtype=dtype).uniform_(0, 1)
    return -log(-log(u, eps), eps)


def sinkhorn_sorting_operator(r, n_iters=8):
    n = r.shape[1]
    for _ in range(n_iters):
        r = r - torch.logsumexp(r, dim=2, keepdim=True)
        r = r - torch.logsumexp(r, dim=1, keepdim=True)
    return torch.exp(r)


def gumbel_sinkhorn(r, n_iters=8, temperature=0.7):
    r = log(r)
    gumbel = sample_gumbel(r.shape, r.device, r.dtype)
    r = (r + gumbel) / temperature
    return sinkhorn_sorting_operator(r, n_iters)


def differentiable_topk(x, k, temperature=1.):
    *_, n, dim = x.shape
    topk_tensors = []

    for i in range(k):
        is_last = i == (k - 1)
        values, indices = (x / temperature).softmax(dim=-1).topk(1, dim=-1)
        topks = torch.zeros_like(x).scatter_(-1, indices, values)
        topk_tensors.append(topks)
        if not is_last:
            x.scatter_(-1, indices, float('-inf'))

    topks = torch.cat(topk_tensors, dim=-1)
    return topks.reshape(*_, k * n, dim)



class VQRec(SequentialRecommender):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        # VQRec args
        self.code_dim = config['code_dim']
        self.code_cap = config['code_cap']
        self.pq_codes = dataset.pq_codes
        # self.neg_code = neg_code
        self.temperature = config['temperature']
        self.index_assignment_flag = False
        self.sinkhorn_iter = config['sinkhorn_iter']
        self.fake_idx_ratio = config['fake_idx_ratio']


        # load parameters info
        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.hidden_size = config['hidden_size']  # same as embedding_size
        self.inner_size = config['inner_size']  # the dimensionality in feed-forward layer
        self.hidden_dropout_prob = config['hidden_dropout_prob']
        self.attn_dropout_prob = config['attn_dropout_prob']
        self.hidden_act = config['hidden_act']
        self.layer_norm_eps = config['layer_norm_eps']
        self.id_dict = dataset.field2token_id['item_id']
        self.id_dict = self.reverse_dictionary(self.id_dict)

        self.initializer_range = config['initializer_range']
        self.loss_type = config['loss_type']

        # define layers and loss
        self.pq_code_embedding = nn.Embedding(
            self.code_dim * (1 + self.code_cap), self.hidden_size, padding_idx=0)  # 加1是留给pad的
        self.reassigned_code_embedding = None

        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps
        )
        self.trans_matrix = nn.Parameter(torch.randn(self.code_dim, self.code_cap + 1, self.code_cap + 1))

        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        if self.loss_type == 'BPR':
            raise NotImplementedError()
        elif self.loss_type == 'CE':
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['CE']!")

        # parameters initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """ Initialize the weights """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

            
    def reverse_dictionary(self, d: dict):
        temp_dict = {}
        for k, v in d.items():
            if v == '[PAD]':
                continue
            try:
                temp_dict[v] = int(k[2:]) # int(k[2:])是因为k是'0-123'这种格式
            except ValueError:
                print(f"Warning: Key '{k}' with value '{v}' cannot be converted to int. Skipping.")
                continue
        return temp_dict
    

    def code_projection(self):
        doubly_stochastic_matrix = gumbel_sinkhorn(torch.exp(self.trans_matrix), n_iters=self.sinkhorn_iter)
        trans = differentiable_topk(doubly_stochastic_matrix.reshape(-1, self.code_cap + 1), 1)
        trans = torch.ceil(trans.reshape(-1, self.code_cap + 1, self.code_cap + 1))
        raw_embed = self.pq_code_embedding.weight.reshape(self.code_dim, self.code_cap + 1, -1)
        trans_embed = torch.bmm(trans, raw_embed).reshape(-1, self.hidden_size)
        return trans_embed
            
    def forward(self, item_seq, item_seq_len):
        print(item_seq[0])
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        #pq_code是(item_num, code_dim(32)), 其中每个dim的取值在[0, code_cap(256)]之间
        #若index为0，则表示padding
        pq_code_seq = self.pq_codes[item_seq]
        if self.index_assignment_flag:
            pq_code_emb = F.embedding(pq_code_seq, self.reassigned_code_embedding, padding_idx=0).mean(dim=-2)
        else:
            pq_code_emb = self.pq_code_embedding(pq_code_seq).mean(dim=-2)
        input_emb = pq_code_emb + position_embedding
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        extended_attention_mask = self.get_attention_mask(item_seq)

        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        
        output = trm_output[-1]
        output = self.gather_indexes(output, item_seq_len - 1)
        return output  # [B H],输出是个embedding

    def calculate_item_emb(self):
        if self.index_assignment_flag:
            pq_code_emb = F.embedding(self.pq_codes, self.reassigned_code_embedding, padding_idx=0).mean(dim=-2)
        else:
            pq_code_emb = self.pq_code_embedding(self.pq_codes).mean(dim=-2)  # self.pq_codes
        return pq_code_emb  # [B H]

    def generate_fake_neg_item_emb(self, item_index):
        rand_idx = torch.randint_like(input=item_index, high=self.code_cap)
        # flatten pq codes
        base_id = (torch.arange(self.code_dim).to(item_index.device) * (self.code_cap + 1)).unsqueeze(0)
        rand_idx = rand_idx + base_id + 1
        
        mask = torch.bernoulli(torch.full_like(item_index, self.fake_idx_ratio, dtype=torch.float))
        fake_item_idx = torch.where(mask > 0, rand_idx, item_index)
        return self.pq_code_embedding(fake_item_idx).mean(dim=-2)

    def seq_item_contrastive_task(self, seq_output, same_pos_id, interaction):
        pos_id = interaction['item_id']
        pos_pq_code = self.pq_codes[pos_id]
        if self.index_assignment_flag:
            pos_items_emb = F.embedding(pos_pq_code, self.reassigned_code_embedding, padding_idx=0).mean(dim=-2)
        else:
            pos_items_emb = self.pq_code_embedding(pos_pq_code).mean(dim=-2)
        pos_items_emb = F.normalize(pos_items_emb, dim=1)

        pos_logits = (seq_output * pos_items_emb).sum(dim=1, keepdim=True) / self.temperature
        pos_logits = torch.exp(pos_logits)

        neg_logits = torch.matmul(seq_output, pos_items_emb.transpose(0, 1)) / self.temperature  # 乘转置后的得到2048x2048的，就是相当于每一条表示对每一个target的预测
        neg_logits = torch.where(same_pos_id, torch.tensor([0], dtype=torch.float, device=same_pos_id.device), neg_logits)  # 这行意思是为same_pos_id里面值为true时用的是[0]这个张量，是false时用的是neg_logits
        neg_logits = torch.exp(neg_logits).sum(dim=1).reshape(-1, 1)

        fake_item_emb = self.generate_fake_neg_item_emb(pos_pq_code)
        fake_item_emb = F.normalize(fake_item_emb, dim=-1)
        fake_logits = (seq_output * fake_item_emb).sum(dim=1, keepdim=True) / self.temperature
        fake_logits = torch.exp(fake_logits)

        loss = -torch.log(pos_logits / (neg_logits + fake_logits))
        return loss.mean()
    
    def pretrain(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        seq_output = F.normalize(seq_output, dim=1)

        # Remove sequences with the same next item
        pos_id = interaction['item_id']
        same_pos_id = (pos_id.unsqueeze(1) == pos_id.unsqueeze(0))  # 这行是相当于把一个个单独的target拿出来和2048个target比较，在出现的位置标为true
        same_pos_id = torch.logical_xor(same_pos_id, torch.eye(pos_id.shape[0], dtype=torch.bool, device=pos_id.device))  # 这行时生成主对角线全为true的元素
        # 如果一个target只在这一个batch里唯一，第一行和用torch.eye出来的元素应该完全一样，这两行的目的就是通过和主对角线元素异或的方式将重复出现的target标出来然后在做负对比的时候把这个给mask掉，因为这样的负样本对是不可用的
        return self.seq_item_contrastive_task(seq_output, same_pos_id, interaction)

    def fedtrain(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        seq_output = F.normalize(seq_output, dim=1)
        pos_id = interaction['item_id']
        pos_pq_code = self.pq_codes[pos_id]
        neg_items_emb = self.pq_code_embedding(self.neg_code).mean(dim=-2)
        neg_items_emb = F.normalize(neg_items_emb, dim=1)
        pos_items_emb = self.pq_code_embedding(pos_pq_code).mean(dim=-2)
        pos_items_emb = F.normalize(pos_items_emb, dim=1)

        pos_logits = (seq_output * pos_items_emb).sum(dim=1, keepdim=True) / self.temperature
        pos_logits = torch.exp(pos_logits)

        neg_logits = torch.matmul(seq_output, neg_items_emb.transpose(0, 1)) / self.temperature
        neg_logits = torch.exp(neg_logits).sum(dim=1).reshape(-1, 1)

        fake_item_emb = self.generate_fake_neg_item_emb(pos_pq_code)
        fake_item_emb = F.normalize(fake_item_emb, dim=-1)
        fake_logits = (seq_output * fake_item_emb).sum(dim=1, keepdim=True) / self.temperature
        fake_logits = torch.exp(fake_logits)

        loss = -torch.log(pos_logits / (neg_logits + fake_logits))
        return loss.mean()

    def calculate_loss(self, interaction):
        # if self.train_stage == 'pretrain':
        #     return self.pretrain(interaction)
        # elif self.train_stage == 'fedtrain':
        #     return self.fedtrain(interaction)
        
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        #数据
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]
        if self.loss_type == 'BPR':
            raise NotImplementedError()
        else:  # self.loss_type = 'CE'
            test_item_emb = self.calculate_item_emb()#所有的item的32位code求平均
            
            if self.temperature > 0:
                seq_output = F.normalize(seq_output, dim=-1)
                test_item_emb = F.normalize(test_item_emb, dim=-1)
            
            logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
            
            if self.temperature > 0:
                logits /= self.temperature
            
            loss = self.loss_fct(logits, pos_items)
            return loss

    def predict(self, interaction):
        raise NotImplementedError()

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.calculate_item_emb()
        
        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            test_items_emb = F.normalize(test_items_emb, dim=-1)
        
        scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))  # [B n_items]
        return scores


class VQRec_CDCL(SequentialRecommender):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        # VQRec args
        self.code_dim = config['code_dim']
        self.code_cap = config['code_cap']
        self.pq_codes = dataset.pq_codes
        # self.neg_code = neg_code
        self.temperature = config['temperature']
        self.index_assignment_flag = False
        self.sinkhorn_iter = config['sinkhorn_iter']
        self.fake_idx_ratio = config['fake_idx_ratio']

        self.train_stage = config['train_stage']
        assert self.train_stage in [
            'pretrain', 'inductive_ft', 'fedtrain'
        ], f'Unknown train stage: [{self.train_stage}]'

        # load parameters info
        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.hidden_size = config['hidden_size']  # same as embedding_size
        self.inner_size = config['inner_size']  # the dimensionality in feed-forward layer
        self.hidden_dropout_prob = config['hidden_dropout_prob']
        self.attn_dropout_prob = config['attn_dropout_prob']
        self.hidden_act = config['hidden_act']
        self.layer_norm_eps = config['layer_norm_eps']
        self.id_dict = dataset.field2token_id['item_id']
        self.id_dict = self.reverse_dictionary(self.id_dict)
        self.cl_weight = config['cl_weight']
        self.dataset = str(config['dataset'])
        self.pq_data = str(config['pq_data'])
        self.dataset_abbrev = self.dataset[0] # 取第一个数据集的首字母作为缩写
        self.dataset_abbrev_other = self.pq_data.replace(self.dataset_abbrev, '') # 取另一个数据集的首字母作为缩写
        self.plm_size = config['plm_size']

        self.initializer_range = config['initializer_range']
        self.loss_type = config['loss_type']

        # define layers and loss
        self.pq_code_embedding = nn.Embedding(
            self.code_dim * (1 + self.code_cap), self.hidden_size, padding_idx=0)  # 加1是留给pad的
        self.reassigned_code_embedding = None

        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps
        )
        self.trans_matrix = nn.Parameter(torch.randn(self.code_dim, self.code_cap + 1, self.code_cap + 1))
        self.CD_mode = config['CD_mode']
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)
        self.text_layer = nn.Sequential(
            nn.Linear(self.plm_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.hidden_size)
        )
        self.summary_mode = config['summary_mode']
        if config['summary_mode'] == "CDTest" or config['summary_mode'] == "CD&Mean" or config['summary_mode'] == "CD&LLMEasy":
            self.seq2final_emb = {}
            print("Using CDTest mode for VQRec_CDCL...")
            
            if self.CD_mode == "Mean":
                file_path_seq2seq = os.path.join(
                    config['data_path'][:-1].rstrip('/'),      # 去掉末尾斜杠以防重复
                    self.pq_data,
                    'CDTest',
                    f'{self.pq_data}.{self.dataset_abbrev}_to_{self.dataset_abbrev_other}_top5.txt'
                )
            else:  # CD_mode == "Summary"
                file_path_seq2seq = os.path.join(
                    config['data_path'][:-1].rstrip('/'),
                    self.pq_data,
                    'CDTest',
                    f'{self.pq_data}.{self.dataset_abbrev}_to_{self.dataset_abbrev_other}_top5_summary.txt'
                )
            file_path_another_domain_seq2SeqEmb = os.path.join(
                config['data_path'][:-1].rstrip('/'),
                self.pq_data,
                'CDTest',
                f'seq2seqEmb_VQRec_train_{self.dataset_abbrev_other}.pkl'
            )
            import pickle
            with open(file_path_another_domain_seq2SeqEmb, 'rb') as f:
                self.another_domain_seq2SeqEmb = pickle.load(f)
            
            with open(file_path_seq2seq, 'r', encoding='utf-8') as file:
                lines = file.readlines()
                self.seq2another_domain_top5_seq = {}
                for line in lines:
                    seq_a, seqs_b = line.strip().split('\t')
                    seqs_b_list = seqs_b.split(',')
                    self.seq2another_domain_top5_seq[seq_a] = seqs_b_list
            self.another_domain_layer = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.LeakyReLU(),
                nn.Linear(self.hidden_size, self.hidden_size)
            )
        self.text_emb = None

        if self.loss_type == 'BPR':
            raise NotImplementedError()
        elif self.loss_type == 'CE':
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['CE']!")

        # parameters initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """ Initialize the weights """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_summary(self, item_seq):
        if self.summary_mode == "Mean":
            np_item_seq = np.array(item_seq.cpu().numpy(), dtype=np.int64)
            summary = self.text_emb[np_item_seq]
            summary = np.mean(summary, axis=-2)
            return summary
        assert self.seq2bert is not None, "seq2bert is not initialized!"
        assert self.another_domain_seq2SeqEmb is not None, "another_domain_seq2SeqEmb is not initialized!"
        assert self.seq2another_domain_top5_seq is not None, "seq2another_domain_top5_seq is not initialized!"
        batch_list = self.seq2bert.get_batch_list(item_seq, self.training)
        batch_size = len(batch_list)
        batch_embs = []
        for i in range(batch_size):
            seq_a = batch_list[i]
            if seq_a in self.seq2final_emb.keys():
                batch_embs.append(self.seq2final_emb[seq_a])
                continue
            top5_seqs_b = self.seq2another_domain_top5_seq.get(seq_a, [])
            if len(top5_seqs_b) == 0:
                raise ValueError(f"No top5 sequences found for sequence: {seq_a}")
            topk = len(top5_seqs_b)
            emb_list = []
            for seq_b in top5_seqs_b:
                emb = self.another_domain_seq2SeqEmb.get(seq_b, None)
                if emb is not None:
                    emb_list.append(emb)
                else:
                    print(f"Warning: No embedding found for sequence: {seq_b}")
                    raise ValueError(f"No embedding found for sequence: {seq_b}")
            if len(emb_list) == topk:
                emb_array = np.array(emb_list)
                mean_emb = np.mean(emb_array, axis=0)
            else:
                raise ValueError(f"Expected {topk} embeddings, but got {len(emb_list)} for sequence: {seq_a}")
            batch_embs.append(mean_emb)
            self.seq2final_emb[seq_a] = mean_emb
        batch_embs_array = np.array(batch_embs, dtype=np.float32)
        if self.summary_mode == "CD&LLMEasy":
            LLMEasy_emb = self.seq2bert.get_batch(item_seq, self.training)
            return batch_embs_array, LLMEasy_emb
        if self.summary_mode == "CD&Mean":
            np_item_seq = np.array(item_seq.cpu().numpy(), dtype=np.int64)
            summary = self.text_emb[np_item_seq]
            summary = np.mean(summary, axis=-2)
            return batch_embs_array, summary
            
        return batch_embs_array


    def init_seq2bert(self, seq2bert):
        self.seq2bert = seq2bert
        self.seq2bert.id_dict = self.id_dict
            
    def reverse_dictionary(self, d: dict):
        temp_dict = {}
        for k, v in d.items():
            if v == '[PAD]':
                continue
            try:
                temp_dict[v] = int(k[2:]) # int(k[2:])是因为k是'0-123'这种格式
            except ValueError:
                print(f"Warning: Key '{k}' with value '{v}' cannot be converted to int. Skipping.")
                continue
        return temp_dict
    

    def code_projection(self):
        doubly_stochastic_matrix = gumbel_sinkhorn(torch.exp(self.trans_matrix), n_iters=self.sinkhorn_iter)
        trans = differentiable_topk(doubly_stochastic_matrix.reshape(-1, self.code_cap + 1), 1)
        trans = torch.ceil(trans.reshape(-1, self.code_cap + 1, self.code_cap + 1))
        raw_embed = self.pq_code_embedding.weight.reshape(self.code_dim, self.code_cap + 1, -1)
        trans_embed = torch.bmm(trans, raw_embed).reshape(-1, self.hidden_size)
        return trans_embed
            
    def forward(self, item_seq, item_seq_len):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        #pq_code是(item_num, code_dim(32)), 其中每个dim的取值在[0, code_cap(256)]之间
        #若index为0，则表示padding
        pq_code_seq = self.pq_codes[item_seq]
        if self.index_assignment_flag:
            pq_code_emb = F.embedding(pq_code_seq, self.reassigned_code_embedding, padding_idx=0).mean(dim=-2)
        else:
            pq_code_emb = self.pq_code_embedding(pq_code_seq).mean(dim=-2)
        input_emb = pq_code_emb + position_embedding
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        extended_attention_mask = self.get_attention_mask(item_seq)

        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        
        output = trm_output[-1]
        output = self.gather_indexes(output, item_seq_len - 1)
        return output  # [B H],输出是个embedding

    def calculate_item_emb(self):
        if self.index_assignment_flag:
            pq_code_emb = F.embedding(self.pq_codes, self.reassigned_code_embedding, padding_idx=0).mean(dim=-2)
        else:
            pq_code_emb = self.pq_code_embedding(self.pq_codes).mean(dim=-2)  # self.pq_codes
        return pq_code_emb  # [B H]

    def generate_fake_neg_item_emb(self, item_index):
        rand_idx = torch.randint_like(input=item_index, high=self.code_cap)
        # flatten pq codes
        base_id = (torch.arange(self.code_dim).to(item_index.device) * (self.code_cap + 1)).unsqueeze(0)
        rand_idx = rand_idx + base_id + 1
        
        mask = torch.bernoulli(torch.full_like(item_index, self.fake_idx_ratio, dtype=torch.float))
        fake_item_idx = torch.where(mask > 0, rand_idx, item_index)
        return self.pq_code_embedding(fake_item_idx).mean(dim=-2)

    def seq_item_contrastive_task(self, seq_output, same_pos_id, interaction):
        pos_id = interaction['item_id']
        pos_pq_code = self.pq_codes[pos_id]
        if self.index_assignment_flag:
            pos_items_emb = F.embedding(pos_pq_code, self.reassigned_code_embedding, padding_idx=0).mean(dim=-2)
        else:
            pos_items_emb = self.pq_code_embedding(pos_pq_code).mean(dim=-2)
        pos_items_emb = F.normalize(pos_items_emb, dim=1)

        pos_logits = (seq_output * pos_items_emb).sum(dim=1, keepdim=True) / self.temperature
        pos_logits = torch.exp(pos_logits)

        neg_logits = torch.matmul(seq_output, pos_items_emb.transpose(0, 1)) / self.temperature  # 乘转置后的得到2048x2048的，就是相当于每一条表示对每一个target的预测
        neg_logits = torch.where(same_pos_id, torch.tensor([0], dtype=torch.float, device=same_pos_id.device), neg_logits)  # 这行意思是为same_pos_id里面值为true时用的是[0]这个张量，是false时用的是neg_logits
        neg_logits = torch.exp(neg_logits).sum(dim=1).reshape(-1, 1)

        fake_item_emb = self.generate_fake_neg_item_emb(pos_pq_code)
        fake_item_emb = F.normalize(fake_item_emb, dim=-1)
        fake_logits = (seq_output * fake_item_emb).sum(dim=1, keepdim=True) / self.temperature
        fake_logits = torch.exp(fake_logits)

        loss = -torch.log(pos_logits / (neg_logits + fake_logits))
        return loss.mean()
    
    def pretrain(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        seq_output = F.normalize(seq_output, dim=1)

        # Remove sequences with the same next item
        pos_id = interaction['item_id']
        same_pos_id = (pos_id.unsqueeze(1) == pos_id.unsqueeze(0))  # 这行是相当于把一个个单独的target拿出来和2048个target比较，在出现的位置标为true
        same_pos_id = torch.logical_xor(same_pos_id, torch.eye(pos_id.shape[0], dtype=torch.bool, device=pos_id.device))  # 这行时生成主对角线全为true的元素
        # 如果一个target只在这一个batch里唯一，第一行和用torch.eye出来的元素应该完全一样，这两行的目的就是通过和主对角线元素异或的方式将重复出现的target标出来然后在做负对比的时候把这个给mask掉，因为这样的负样本对是不可用的
        return self.seq_item_contrastive_task(seq_output, same_pos_id, interaction)

    def fedtrain(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        seq_output = F.normalize(seq_output, dim=1)
        pos_id = interaction['item_id']
        pos_pq_code = self.pq_codes[pos_id]
        neg_items_emb = self.pq_code_embedding(self.neg_code).mean(dim=-2)
        neg_items_emb = F.normalize(neg_items_emb, dim=1)
        pos_items_emb = self.pq_code_embedding(pos_pq_code).mean(dim=-2)
        pos_items_emb = F.normalize(pos_items_emb, dim=1)

        pos_logits = (seq_output * pos_items_emb).sum(dim=1, keepdim=True) / self.temperature
        pos_logits = torch.exp(pos_logits)

        neg_logits = torch.matmul(seq_output, neg_items_emb.transpose(0, 1)) / self.temperature
        neg_logits = torch.exp(neg_logits).sum(dim=1).reshape(-1, 1)

        fake_item_emb = self.generate_fake_neg_item_emb(pos_pq_code)
        fake_item_emb = F.normalize(fake_item_emb, dim=-1)
        fake_logits = (seq_output * fake_item_emb).sum(dim=1, keepdim=True) / self.temperature
        fake_logits = torch.exp(fake_logits)

        loss = -torch.log(pos_logits / (neg_logits + fake_logits))
        return loss.mean()

    def calculate_loss(self, interaction):
        # if self.train_stage == 'pretrain':
        #     return self.pretrain(interaction)
        # elif self.train_stage == 'fedtrain':
        #     return self.fedtrain(interaction)
        
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        #数据
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]
        
        if self.loss_type == 'BPR':
            raise NotImplementedError()
        else:  # self.loss_type = 'CE'
            test_item_emb = self.calculate_item_emb()#所有的item的32位code求平均
            
            if self.temperature > 0:
                seq_output = F.normalize(seq_output, dim=-1)
                test_item_emb = F.normalize(test_item_emb, dim=-1)
            
            logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
            
            if self.temperature > 0:
                logits /= self.temperature
            
            loss = self.loss_fct(logits, pos_items)
            if self.summary_mode == "CD&LLMEasy":
                codes_emb, LLMEasy_emb = self.get_summary(item_seq)  # np.ndarray [B, 768]
                assert type(codes_emb) == np.ndarray and type(LLMEasy_emb) == np.ndarray
                codes_emb = torch.tensor(codes_emb, dtype=torch.float32, device=item_seq.device)
                LLMEasy_emb = torch.tensor(LLMEasy_emb, dtype=torch.float32, device=item_seq.device)
                text_emb_codes = self.another_domain_layer(codes_emb)
                text_emb_LLMEasy = self.text_layer(LLMEasy_emb)
                text_emb_codes = self.LayerNorm(text_emb_codes)
                text_emb_LLMEasy = self.LayerNorm(text_emb_LLMEasy)
                text_emb_codes = self.dropout(text_emb_codes)
                text_emb_LLMEasy = self.dropout(text_emb_LLMEasy)
                loss_cl_codes = self.contrastive_loss_cosine(seq_output, text_emb_codes)
                loss_cl_LLMEasy = self.contrastive_loss_cosine(seq_output, text_emb_LLMEasy)
                loss += (loss_cl_codes + loss_cl_LLMEasy) * self.cl_weight
                return loss
            if self.summary_mode == "CD&Mean":
                codes_emb, mean_emb = self.get_summary(item_seq)  # np.ndarray [B, 768]
                assert type(codes_emb) == np.ndarray and type(mean_emb) == np.ndarray
                codes_emb = torch.tensor(codes_emb, dtype=torch.float32, device=item_seq.device)
                mean_emb = torch.tensor(mean_emb, dtype=torch.float32, device=item_seq.device)
                text_emb_codes = self.another_domain_layer(codes_emb)
                text_emb_mean = self.text_layer(mean_emb)
                text_emb = (text_emb_codes + text_emb_mean) / 2
            else:
                codes_emb = self.get_summary(item_seq)  # np.ndarray [B, 768]
                assert type(codes_emb) == np.ndarray
                codes_emb = torch.tensor(codes_emb, dtype=torch.float32, device=item_seq.device)
                if self.summary_mode == "CDTest":
                    #10: 63 (cl_loss: main_loss)
                    text_emb = self.another_domain_layer(codes_emb)
                else:
                    text_emb = self.text_layer(codes_emb)
            text_emb = self.LayerNorm(text_emb)
            text_emb = self.dropout(text_emb)
            loss_cl = self.contrastive_loss_cosine(seq_output, text_emb)
            loss += loss_cl * self.cl_weight
            return loss

    def predict(self, interaction):
        raise NotImplementedError()

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.calculate_item_emb()
        
        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            test_items_emb = F.normalize(test_items_emb, dim=-1)
        
        scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))  # [B n_items]
        return scores
    

    def contrastive_loss_cosine(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        assert z1.shape == z2.shape and z1.dim() == 2
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        logits_12 = z1 @ z2.t()
        logits_21 = z2 @ z1.t()

        labels = torch.arange(z1.size(0), device=z1.device)

        loss_12 = F.cross_entropy(logits_12, labels)
        loss_21 = F.cross_entropy(logits_21, labels)

        return 0.5 * (loss_12 + loss_21)
