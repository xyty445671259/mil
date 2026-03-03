from __future__ import print_function

import numpy as np

import argparse

import torch
import torch.nn as nn
import pdb
import os
import pandas as pd
from utils.utils import *
from math import floor
from utils.eval_utils import initiate_model as initiate_model
from models.model_clam import CLAM_MB, CLAM_SB
from models import get_encoder
from types import SimpleNamespace
from collections import namedtuple
import h5py
import yaml
from wsi_core.batch_process_utils import initialize_df, initialize_df_v2
from vis_utils.heatmap_utils import initialize_wsi, drawHeatmap, drawHeatmap_v2, compute_from_patches, initialize_wsi_v2, compute_from_patches_v2, compute_from_patches_v3
from wsi_core.wsi_utils import sample_rois
from utils.file_utils import save_hdf5
from tqdm import tqdm
from ForgroundSeg import ModelRunner
from PatchGenerate import PatchGenerator

parser = argparse.ArgumentParser(description='Heatmap inference script')
parser.add_argument('--save_exp_code', type=str, default=None,
                    help='experiment code')
parser.add_argument('--overlap', type=float, default=None)
parser.add_argument('--config_file', type=str, default="heatmap_config_template.yaml")
args = parser.parse_args()
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infer_single_slide(model, features, label, reverse_label_dict, k=1):
    features = features.to(device)
    with torch.inference_mode():
        if isinstance(model, (CLAM_SB, CLAM_MB)):
            model_results_dict = model(features)
            logits, Y_prob, Y_hat, A, _ = model(features)
            Y_hat = Y_hat.item()

            if isinstance(model, (CLAM_MB,)):
                A = A[Y_hat]

            A = A.view(-1, 1).cpu().numpy()

        else:
            raise NotImplementedError

        print('Y_hat: {}, Y: {}, Y_prob: {}'.format(reverse_label_dict[Y_hat], label, ["{:.4f}".format(p) for p in Y_prob.cpu().flatten()]))	
        
        probs, ids = torch.topk(Y_prob, k)
        probs = probs[-1].cpu().numpy()
        ids = ids[-1].cpu().numpy()
        preds_str = np.array([reverse_label_dict[idx] for idx in ids])

    return ids, preds_str, probs, A

def load_params(df_entry, params):
    for key in params.keys():
        if key in df_entry.index:
            dtype = type(params[key])
            val = df_entry[key] 
            val = dtype(val)
            if isinstance(val, str):
                if len(val) > 0:
                    params[key] = val
            elif not np.isnan(val):
                params[key] = val
            else:
                pdb.set_trace()

    return params

def parse_config_dict(args, config_dict):
    if args.save_exp_code is not None:
        config_dict['exp_arguments']['save_exp_code'] = args.save_exp_code
    if args.overlap is not None:
        config_dict['patching_arguments']['overlap'] = args.overlap
    return config_dict

if __name__ == '__main__':
    config_path = os.path.join('heatmaps/configs', args.config_file)
    config_dict = yaml.safe_load(open(config_path, 'r'))
    config_dict = parse_config_dict(args, config_dict)
    model_src = "/home/xuanyu/palgo/core_ins"
    df = pd.read_csv('csv/val.csv')
    
    for key, value in config_dict.items():
        if isinstance(value, dict):
            print('\n'+key)
            for value_key, value_value in value.items():
                print (value_key + " : " + str(value_value))
        else:
            print ('\n'+key + " : " + str(value))
            
    args = config_dict
    patch_args = argparse.Namespace(**args['patching_arguments'])
    data_args = argparse.Namespace(**args['data_arguments'])
    model_args = args['model_arguments']
    model_args.update({'n_classes': args['exp_arguments']['n_classes']})
    model_args = argparse.Namespace(**model_args)
    encoder_args = args['encoder_arguments']
    encoder_args = argparse.Namespace(**encoder_args)
    exp_args = argparse.Namespace(**args['exp_arguments'])
    heatmap_args = argparse.Namespace(**args['heatmap_arguments'])
    
    patch_size = patch_args.patch_size
    step_size = patch_size * (1 - patch_args.overlap)
    work_mpp = args['exp_arguments']['work_mpp']
    def_vis_params = {'vis_level': -1, 'line_thickness': 250}
    def_patch_params = {'use_padding': True, 'contour_fn': 'four_pt'}

#这里留了两种模式？ 一种是直接从csv来读，这样就是直接在训练的那批数据上可视化。或者说，我指定要可视化哪些图就用这种方式 
# 还有一种是已经训练好了模型，直接拿来推。换言之是指定目录，这个我不知道minio上咋放，到时候看看怎么改
    # if data_args.process_list is None:
    #     if isinstance(data_args.data_dir, list):
    #         slides = []
    #         for data_dir in data_args.data_dir:
    #             slides.extend(os.listdir(data_dir))
    #     else:
    #         slides = sorted(os.listdir(data_args.data_dir))
    #     slides = [slide for slide in slides if data_args.slide_ext in slide]
    #     df = initialize_df(slides, def_seg_params, def_filter_params, def_vis_params, def_patch_params, use_heatmap_args=False)
        
    # else:
    df = pd.read_csv(os.path.join('heatmaps/process_lists', data_args.process_list))
    # df = pd.read_csv(os.path.join('csv', data_args.process_list))

    df = initialize_df_v2(df, def_vis_params, def_patch_params, use_heatmap_args=False)
        
    #通过csv控制是否处理某些样本，不知道用不用得到？ 可能推理中断的时候可以利用到，暂时放着了
    mask = df['process'] == 1
    process_stack = df[mask].reset_index(drop=True)
    total = len(process_stack)
    print('\nlist of slides to process: ')
    print(process_stack.head(len(process_stack)))

    print('\ninitializing model from checkpoint')
    ckpt_path = model_args.ckpt_path
    print('\nckpt path: {}'.format(ckpt_path))
    
    if model_args.initiate_fn == 'initiate_model':
        model =  initiate_model(model_args, ckpt_path)
    else:
        raise NotImplementedError

    feature_extractor, img_transforms = get_encoder(encoder_args.model_name, target_img_size=encoder_args.target_img_size)
    _ = feature_extractor.eval()
    feature_extractor = feature_extractor.to(device)
    print('Done!')

    label_dict =  data_args.label_dict
    class_labels = list(label_dict.keys())
    class_encodings = list(label_dict.values())
    reverse_label_dict = {class_encodings[i]: class_labels[i] for i in range(len(class_labels))} 
    

    os.makedirs(exp_args.raw_save_dir, exist_ok=True)


    with ModelRunner(model_src, version=None, strict_ancestor_alg=False) as runner:
        for i in tqdm(range(len(process_stack))):
            slide_name = process_stack.loc[i, 'slide_id']
            print('\nprocessing: ', slide_name)	

            try:
                label = process_stack.loc[i, 'label']
            except KeyError:
                label = 'Unspecified'

            slide_id = slide_name
            if not isinstance(label, str):
                grouping = reverse_label_dict[label]
            else:
                grouping = label


            # r_slide_save_dir = os.path.join(exp_args.raw_save_dir, exp_args.save_exp_code, str(grouping),  slide_id)
            r_slide_save_dir = exp_args.raw_save_dir
            h5_exsit_dir = exp_args.h5_exsit_dir
            pt_exsit_dir = exp_args.pt_exsit_dir
            os.makedirs(r_slide_save_dir, exist_ok=True)

            
            print('slide id: ', slide_id)

            if isinstance(data_args.data_dir, str):
                slide_path = os.path.join(data_args.data_dir, slide_name)
            elif isinstance(data_args.data_dir, dict):
                data_dir_key = process_stack.loc[i, data_args.data_dir_key]
                slide_path = os.path.join(data_args.data_dir[data_dir_key], slide_name)
            else:
                raise NotImplementedError
            slide_path = df['imagePath'][i]
            
            # Load segmentation and filter parameters
            vis_params = def_vis_params.copy()

            vis_params = load_params(process_stack.loc[i], vis_params)

            features_path = os.path.join(r_slide_save_dir, slide_id+'.pt')
            h5_exist = os.path.join(h5_exsit_dir, slide_id + '.h5')
            pt_exist = os.path.join(pt_exsit_dir, slide_id + '.pt')

            ##### check if feature files exist ######
            if os.path.isfile(h5_exist):
                # 如果h5文件存在，h5文件中有coords和features，不需要调用initialize_wsi_v2
                print('Found h5 file, loading features and coords from h5 file')
                features_array, coords_array = compute_from_patches_v3(h5_exist, coords=None)
            elif os.path.isfile(pt_exist):
                # 如果pt文件存在，需要先调用initialize_wsi_v2获取coords，然后从pt文件读取features
                print('Found pt file, initializing WSI object to get coords')
                coords = initialize_wsi_v2(slide_path, slide_id, patch_size, step_size, runner)
                print('Done! Loading features from pt file')
                features_array, coords_array = compute_from_patches_v3(pt_exist, coords)
            else:
                # 如果都不存在，使用v2从patches提取特征
                print('No feature files found, initializing WSI object and extracting features from patches')
                coords = initialize_wsi_v2(slide_path, slide_id, patch_size, step_size, runner)
                print('Done!')
                _, _, features_array, coords_array = compute_from_patches_v2(slide_path=slide_path,
                                                coords=coords,
                                                work_mpp = work_mpp, 
                                                model=model, 
                                                feature_extractor=feature_extractor, 
                                                img_transforms=img_transforms,
                                                batch_size=exp_args.batch_size, 
                                                attn_save_path=None, feat_save_path=None, 
                                                ref_scores=None)
            # 转换为torch tensor
            features = torch.from_numpy(features_array)
            coords = coords_array
            process_stack.loc[i, 'bag_size'] = len(features)
            
            Y_hats, Y_hats_str, Y_probs, A = infer_single_slide(model, features, label, reverse_label_dict, exp_args.n_classes)
            del features
            scores = A
            
            # save top 3 predictions
            for c in range(exp_args.n_classes):
                process_stack.loc[i, 'Pred_{}'.format(c)] = Y_hats_str[c]
                process_stack.loc[i, 'p_{}'.format(c)] = Y_probs[c]

            os.makedirs('heatmaps/results/', exist_ok=True)
            if data_args.process_list is not None:
                process_stack.to_csv('heatmaps/results/{}.csv'.format(data_args.process_list.replace('.csv', '')), index=False)
            else:
                process_stack.to_csv('heatmaps/results/{}.csv'.format(exp_args.save_exp_code), index=False)
            


            wsi_kwargs = {'patch_size': patch_size, 'step_size': step_size, 
            'custom_downsample':patch_args.custom_downsample, 'level': patch_args.patch_level, 'use_center_shift': heatmap_args.use_center_shift}

            heatmap_save_name = '{}_blockmap.tiff'.format(slide_id)
            if os.path.isfile(os.path.join(r_slide_save_dir, heatmap_save_name)):
                pass
            else:
                heatmap = drawHeatmap_v2(scores, coords, slide_path, work_mpp, cmap=heatmap_args.cmap, alpha=heatmap_args.alpha, binarize=False, blank_canvas=False,
                                thresh=-1, patch_size = patch_size, convert_to_percentiles=True)
            
                heatmap.save(os.path.join(r_slide_save_dir, '{}_blockmap.png'.format(slide_id)))
                del heatmap


        


