import argparse
import numpy as np
from logging import getLogger
from recbole.config import Config
from recbole.data.dataloader import TrainDataLoader
from recbole.utils import set_color
from recbole.utils import init_seed, init_logger
# from model.vqrec_attprompt import VQRec
from model.vqrec import VQRec, VQRec_CDCL, VQRec_LLMCDCL
from model.full_prompt import model_mlp_id
# from model.vqrec_tid import VQRec
# from vqrec import VQRec
from data.dataset import FederatedDataset
from data.dataset import FdsaDataset
from data.dataset import UniVQRecDataset
from sklearn.model_selection import ParameterGrid
import os
import faiss
import torch
from recbole.data import data_preparation
from trainer import VQRecTrainer
from utils import Seq2BertBank, parse_faiss_index

def load_text_emb(config, dataset):
    # text_embs = []
    file_path = os.path.join(config['data_path'],
                             f"{dataset}.feat1CLS")
    loaded_feat = np.fromfile(file_path, dtype=np.float32).reshape(-1, 768)
    zeros = torch.zeros((1, 768), dtype=torch.float32)
    new_loaded_feat = torch.cat((zeros, torch.from_numpy(loaded_feat)), dim=0)
    # text_embs.append(new_loaded_feat)
    return new_loaded_feat

def load_index(config, logger, field2id_token, item_num):
    code_dim = config['code_dim']
    code_cap = config['code_cap']
    dataset_name = config['dataset']
    index_suffix = config['index_suffix']
    pq_path = config['pq_data']
    if config['index_pretrain_dataset'] is not None:
        index_dataset = config['index_pretrain_dataset']
    else:
        index_dataset = config['dataset']
    index_path = os.path.join(
        config['index_path'],
        pq_path,
        f'{pq_path}.{index_suffix}'
    )
    logger.info(f'Index path: {index_path}')
    uni_index = faiss.read_index(index_path)
    pq_codes, centroid_embeds, coarse_embeds, opq_transform = parse_faiss_index(uni_index)
    assert code_dim == pq_codes.shape[1], pq_codes.shape
    # uint8 -> int32 to reserve 0 padding
    pq_codes = pq_codes.astype(np.int32)
    # 0 for padding
    pq_codes = pq_codes + 1
    # flatten pq codes
    base_id = 0
    for i in range(code_dim):  # 给每个item的每一位加上257，表示从257开始，这样是因为一方面需要每个code的表示需要在一个code embedding里面查找，另一方面是32位的每个维度为256的表是不一样
        pq_codes[:, i] += base_id
        base_id += code_cap + 1

    logger.info('Loading filtered index mapping.')
    filter_id_dct = {}
    with open(
            os.path.join(config['data_path'],
                         f'{dataset_name}.{config["filter_id_suffix"]}'),
            'r', encoding='utf-8') as file:
        for idx, line in enumerate(file):
            filter_id_name = line.strip()
            filter_id_dct[filter_id_name] = idx

    logger.info('Converting indexes.')
    mapped_codes = np.zeros((item_num, code_dim), dtype=np.int32)
    for i, token in enumerate(field2id_token):
        if token == '[PAD]': continue
        mapped_codes[i] = pq_codes[filter_id_dct[token]]
    return torch.LongTensor(mapped_codes)

def change_dict(dict, point):
    for k in dict:
        if k == '[PAD]':
            continue
        dict[k] += point

def finetune(cl_weights=None, model_name='VQRec', dataset='O', pretrained_file='',
             finetune_mode='', lr_rates=None, easycdr_weights=None, **kwargs):
    # configurations initialization
    props = [f'props/{model_name}.yaml', 'props/finetune.yaml']
    print(props)

    # configurations initialization
    config = Config(model=VQRec_LLMCDCL, dataset=dataset, config_file_list=props, config_dict=kwargs)
    finetune_dataset = config['index_pretrain_dataset'][0]
    config_A = Config(model=VQRec_LLMCDCL, dataset=finetune_dataset, config_file_list=props, config_dict=kwargs) #这里的P要进行设置，是要进行微调的单个数据集的首字母缩写
    if cl_weights is None:
        cl_weights = [config['cl_weight']]
    if lr_rates is None:
        lr_rates = [config['learning_rate']]
    if easycdr_weights is None:
        easycdr_weights = [config['easycdr_weight']]

    # OA
    # lr_rates = [5e-5] # for testing
    # lr_rates = [5e-4] # for ablation
    easycdr_weights = [1, 1e-1, 1e-2, 1e-3, 1e-4, 0]
    # easycdr_weights = [1e-1]
    # OP-P
    # lr_rates = [5e-4, 1e-4]
    # easycdr_weights = [1e-2, 1e-3]
    # lr_rates = [5e-4]
    # easycdr_weights = [1e-2, 1e-3]
    # OP-O
    # lr_rates = [3e-4, 5e-4, 8e-4]
    # easycdr_weights = [1e-3, 2e-3, 3e-3, 5e-4]
    for cl_weight in cl_weights:
        for easycdr_weight in easycdr_weights:
            for lr_rate in lr_rates:
                config_A['easycdr_weight'] = easycdr_weight
                config['easycdr_weight'] = easycdr_weight
                config_A['cl_weight'] = cl_weight
                config['cl_weight'] = cl_weight
                config_A['learning_rate'] = lr_rate
                config['learning_rate'] = lr_rate
                config_A['mode'] = 'easyCDR'      # ← 添加                                                                                                         
                config['mode'] = 'easyCDR'        # ← 添加
                init_seed(config['seed'], config['reproducibility'])
                init_seed(config_A['seed'], config['reproducibility'])
                # logger initialization
                init_logger(config_A)
                logger = getLogger()
                logger.info(config_A)
                dataset = FederatedDataset(config_A, pq_codes=None)
                dataset_A = FederatedDataset(config_A, pq_codes=None)
                is_user_mode = True if config['summary_mode'] in ["LLMEasy", "LLM", "withoutSID", "USIDOnly", "Mean", "CDTest", "CD&Mean", "CD&LLMEasy"] else False
                logger.info(dataset_A)
                pretrain_dataset_A = dataset_A.build()[0]
                pq_codes = load_index(config, logger, dataset_A.field2id_token['item_id'], dataset_A.item_num).to(config['device'])
                text_emb = load_text_emb(config, config['index_pretrain_dataset'])
                pretrain_dataset_A.pq_codes = pq_codes
                dataset.pq_codes = pq_codes
                pretrain_data_A = TrainDataLoader(config_A, pretrain_dataset_A, None, shuffle=True)
                train_data, valid_data, test_data = data_preparation(config_A, dataset)

                model_A = VQRec_LLMCDCL(config_A, pretrain_data_A.dataset).to(config['device'])
                model_A.pq_codes.to(config['device'])
                # if is_user_mode: 
                #     model_A.init_seq2bert(seq2bert_A)
                #     model_A.text_emb = np.array(text_emb, dtype=np.float32)

                # model_A.private_codes = model_A.private_codes.to(config['device'])
                if pretrained_file != '':
                    checkpoint = torch.load(pretrained_file)
                    # logger.info(checkpoint['state_dict']['LayerNorm.weight'])
                    logger.info(f'Loading from {pretrained_file}')
                    logger.info(f'Transfer [{checkpoint["config"]["dataset"]}] -> [{dataset}]')
                    model_A.load_state_dict(checkpoint['state_dict'], strict=False)
                # else:
                #     raise ValueError('Pretrained file path is empty!')
                model_A = model_mlp_id(config_A, pretrain_data_A.dataset, model_A).to(config['device'])
                model_A.pq_codes.to(config['device'])
                logger.info(model_A)
                # logger.info(model_A.state_dict()['LayerNorm.weight'])
                trainer = VQRecTrainer(config_A, model_A)
                best_valid_score, best_valid_result = trainer.fit(pretrain_data_A, valid_data, show_progress=True)
                # best_valid_result = trainer.evaluate(valid_data, load_best_model=False, show_progress=True)
                # trainer.saved_model_file = pretrained_file
                test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=True)
                # test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=True, model_file=pretrained_file)

                logger.info(set_color('best valid ', 'yellow') + f': {best_valid_result}')

                logger.info(set_color('test result', 'yellow') + f': {test_result}')

    return config_A['model'], config_A['dataset'], {
        'best_valid_score': best_valid_score,
        'valid_score_bigger': config_A['valid_metric_bigger'],
        'best_valid_result': best_valid_result,
        'test_result': test_result
    }
#同预训练下改微调数据集，全量训练分三步：

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', type=str, default='VQRec', help='model name')
    parser.add_argument('-d', type=str, default='OP', help='dataset name') # 😁
    # OP 😁
    # parser.add_argument('-p', type=str, default='save_OP/VQRec_LLMCDCL-O-10-2026-03-23.pth', help='pre-trained model path')
    # parser.add_argument('-p', type=str, default='save_OP/VQRec_LLMCDCL-P-10-2026-03-23.pth', help='pre-trained model path')
    parser.add_argument('-p', type=str, default=f'save_OP/VQRec_LLMCDCL-O-10-2026-03-23-None-ucodeNone-noUserSID-cl0.001.pth', help='长的是PreCL')
    # parser.add_argument('-p', type=str, default=f'save_OP/VQRec_LLMCDCL-P-10-2026-03-23-None-ucodeNone-noUserSID-cl0.001.pth', help='长的是PreCL')
    # OA 
    # parser.add_argument('-p', type=str, default='save_OA/VQRec_LLMCDCL-O-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth', help='pre-trained model path')
    # parser.add_argument('-p', type=str, default='save_OA/VQRec_LLMCDCL-A-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth', help='pre-trained model path')
    # parser.add_argument('-p', type=str, default=f'save_OA/VQRec_LLMCDCL-A-10-2026-03-06.pth', help='短的是Prefed')
    # parser.add_argument('-p', type=str, default=f'save_OA/VQRec-O-10-2025-10-16.pth', help='pre-trained model path')
    parser.add_argument('-f', type=str, default='', help='fine-tune mode')
    parser.add_argument('--learning_rate', type=float, default=None, help='learning rate override')
    parser.add_argument('--easycdr_weight', type=float, default=None, help='easyCDR sequence CL loss weight')
    parser.add_argument('--cl_weight', type=float, default=None, help='VQRec item/sequence CL weight')
    parser.add_argument('--patient_delta', type=float, default=None, help='Recall guard delta for early stopping')
    parser.add_argument('--gpu_id', type=int, default=None, help='GPU id override')
    args, unparsed = parser.parse_known_args()
    print(args)

    overrides = {}
    if args.patient_delta is not None:
        overrides['patient_delta'] = args.patient_delta
    if args.gpu_id is not None:
        overrides['gpu_id'] = args.gpu_id
    if args.learning_rate is not None:
        overrides['learning_rate'] = args.learning_rate
    if args.easycdr_weight is not None:
        overrides['easycdr_weight'] = args.easycdr_weight
    if args.cl_weight is not None:
        overrides['cl_weight'] = args.cl_weight

    cl_weights = [args.cl_weight] if args.cl_weight is not None else None
    lr_rates = [args.learning_rate] if args.learning_rate is not None else None
    easycdr_weights = [args.easycdr_weight] if args.easycdr_weight is not None else None
    finetune(cl_weights, args.m, args.d, pretrained_file=args.p,
             finetune_mode=args.f, lr_rates=lr_rates,
             easycdr_weights=easycdr_weights, **overrides)
