import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from recbole.model.layers import TransformerEncoder,MLPLayers
from recbole.model.abstract_recommender import SequentialRecommender
import numpy as np  


class id_prompt(SequentialRecommender):
    def __init__(self, config, dataset, vqrec):
        super().__init__(config, dataset)
        self.pq_codes = dataset.pq_codes
        self.index_assignment_flag = False
        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.hidden_size = config['hidden_size']  # same as embedding_size
        self.inner_size = config['inner_size']  # the dimensionality in feed-forward layer
        self.hidden_dropout_prob = config['hidden_dropout_prob']
        self.attn_dropout_prob = config['attn_dropout_prob']
        self.hidden_act = config['hidden_act']
        self.layer_norm_eps = config['layer_norm_eps']
        self.temperature = config['temperature']
        self.reassigned_code_embedding = None
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.prompts = nn.Parameter(torch.randn(1024, self.hidden_size))
        nn.init.xavier_uniform_(self.prompts)
        self.item_trm_encoder = TransformerEncoder(
            n_layers=2,
            n_heads=2,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps
        )
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)
        self.vqrec = vqrec
        self.attn_layer = nn.MultiheadAttention(self.hidden_size, num_heads=4)
        self.concat_layer = nn.Linear(self.hidden_size * 3, self.hidden_size)
        # self.concat_layer = MLPLayers(layers=[3 * self.hidden_size, self.hidden_size], activation='leakyrelu')
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, item_seq, item_seq_len):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.vqrec.position_embedding(position_ids)
        item_emb = self.item_embedding(item_seq)
        item_emb = item_emb + position_embedding
        item_emb = self.LayerNorm(item_emb)
        item_trm_input = self.dropout(item_emb)
        extended_attention_mask = self.vqrec.get_attention_mask(item_seq)
        item_trm_output = self.item_trm_encoder(item_trm_input, extended_attention_mask, output_all_encoded_layers=True)
        item_output = item_trm_output[-1]
        item_output = self.gather_indexes(item_output, item_seq_len - 1)  # [B H]
        feature_output = self.vqrec.forward(item_seq, item_seq_len)
        prompt = self.get_prompt(seq_out=feature_output.unsqueeze(1)).squeeze(1)
        output_concat = torch.cat((prompt, item_output, feature_output), -1)  # [B 2*H]
        output = self.concat_layer(output_concat)
        output = self.LayerNorm(output)
        seq_output = self.dropout(output)#一个embedding
        return seq_output

    def get_prompt(self, seq_out):
        prompt = self.prompts.unsqueeze(1)
        prompt, _ = self.attn_layer(seq_out, prompt, prompt)
        return prompt

    def calculate_item_emb(self):
        return self.vqrec.calculate_item_emb()

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]
        test_item_emb = self.calculate_item_emb()
        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            test_item_emb = F.normalize(test_item_emb, dim=-1)
        logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
        if self.temperature > 0:
            logits /= self.temperature
        loss = self.loss_fct(logits, pos_items)
        return loss

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.calculate_item_emb()
        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            test_item_emb = F.normalize(test_item_emb, dim=-1)
        scores = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
        return scores




class model_mlp_id(SequentialRecommender):
    def __init__(self, config, dataset, vqrec):
        super().__init__(config, dataset)
        self.pq_codes = dataset.pq_codes
        self.index_assignment_flag = False
        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.hidden_size = config['hidden_size']  # same as embedding_size
        self.inner_size = config['inner_size']  # the dimensionality in feed-forward layer
        self.hidden_dropout_prob = config['hidden_dropout_prob']
        self.attn_dropout_prob = config['attn_dropout_prob']
        self.hidden_act = config['hidden_act']
        self.layer_norm_eps = config['layer_norm_eps']
        self.temperature = config['temperature']
        self.reassigned_code_embedding = None
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.item_trm_encoder = TransformerEncoder(
            n_layers=2,
            n_heads=2,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps
        )
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)
        self.vqrec = vqrec
        self.attn_layer = nn.MultiheadAttention(self.hidden_size, num_heads=4)
        self.concat_layer = nn.Linear(self.hidden_size * 2, self.hidden_size)
        # self.concat_layer = MLPLayers(layers=[3 * self.hidden_size, self.hidden_size], activation='leakyrelu')
        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, item_seq, item_seq_len):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.vqrec.position_embedding(position_ids)
        item_emb = self.item_embedding(item_seq)
        item_emb = item_emb + position_embedding
        item_emb = self.LayerNorm(item_emb)
        item_trm_input = self.dropout(item_emb)
        extended_attention_mask = self.vqrec.get_attention_mask(item_seq)
        item_trm_output = self.item_trm_encoder(item_trm_input, extended_attention_mask, output_all_encoded_layers=True)
        item_output = item_trm_output[-1]
        item_output = self.gather_indexes(item_output, item_seq_len - 1)  # [B H]
        feature_output = self.vqrec.forward(item_seq, item_seq_len)
        output_concat = torch.cat((item_output, feature_output), -1)  # [B 2*H]
        output = self.concat_layer(output_concat)
        output = self.LayerNorm(output)
        seq_output = self.dropout(output)#一个embedding
        return seq_output


    def calculate_item_emb(self):
        return self.vqrec.calculate_item_emb()

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]
        test_item_emb = self.calculate_item_emb()

        loss_cl = 0.0
        if self.vqrec.mode == "easyCDR" and self.vqrec.easycdr_weight > 0:
            if self.vqrec.CD_mode != "Bert":
                # 正例加权 + hard negatives (top16-20)
                result = self.vqrec.get_Emb_other_domain(item_seq)
                if isinstance(result, tuple):
                    codes_emb, hard_negatives = result
                else:
                    codes_emb = result
                    hard_negatives = None
                codes_emb = torch.from_numpy(codes_emb).float().to(item_seq.device)  # [B, 300]
                codes_emb = self.vqrec.another_domain_layer(codes_emb)  # [B, 300]
                if hard_negatives is not None:
                    hard_negatives = torch.from_numpy(hard_negatives).float().to(item_seq.device)  # [B, 5, 300]
                    B, N, H = hard_negatives.shape
                    hard_neg_embs = hard_negatives.view(B * N, H)
                    hard_neg_embs = self.vqrec.another_domain_layer(hard_neg_embs)
                    hard_neg_embs = hard_neg_embs.view(B, N, H)
                    hard_neg_embs = self.vqrec.LayerNorm(hard_neg_embs)
                    hard_neg_embs = self.vqrec.dropout(hard_neg_embs)
                codes_emb = self.vqrec.LayerNorm(codes_emb)
                codes_emb = self.vqrec.dropout(codes_emb)
                if hard_negatives is not None:
                    loss_cl = self.vqrec.contrastive_loss_with_inbatch_and_hardneg(
                        seq_output, codes_emb, hard_neg_embs,
                        sequence_keys=self.vqrec.get_batch_list(item_seq),
                    )
                else:
                    loss_cl = self.vqrec.contrastive_loss_cosine(seq_output, codes_emb)
            else:
                codes_emb = self.vqrec.get_Emb_other_domain(item_seq)
                assert type(codes_emb) == np.ndarray
                codes_emb = torch.tensor(codes_emb, dtype=torch.float32, device=item_seq.device)
                codes_emb = self.vqrec.another_domain_layer(codes_emb)
                codes_emb = self.vqrec.LayerNorm(codes_emb)
                codes_emb = self.vqrec.dropout(codes_emb)
                loss_cl = self.vqrec.contrastive_loss_cosine(seq_output, codes_emb)
                print(loss_cl.item())

        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            test_item_emb = F.normalize(test_item_emb, dim=-1)
        logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
        if self.temperature > 0:
            logits /= self.temperature
        loss = self.loss_fct(logits, pos_items)
        loss += self.vqrec.easycdr_weight * loss_cl
        return loss

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.calculate_item_emb()
        if self.temperature > 0:
            seq_output = F.normalize(seq_output, dim=-1)
            test_item_emb = F.normalize(test_item_emb, dim=-1)
        scores = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
        return scores
