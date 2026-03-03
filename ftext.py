import os
import time
import json
import h5py
import cv2
import numpy as np

import math
from tqdm import tqdm
from ForgroundSeg import ModelRunner
from mpAI.common import *
from PatchGenerate import PatchGenerator
from wsi_core.util_classes import *
from wsi_core.wsi_utils import *
from models import get_encoder
import torch
import pandas as pd
from dataset_modules.dataset_h5 import Whole_Slide_Bag_Mpi
from torch.utils.data import DataLoader




def compute_w_loader(output_path, loader, model, verbose = 0):
	"""
	args:
		output_path: directory to save computed features (.h5 file)
		model: pytorch model
		verbose: level of feedback
	"""
	if verbose > 0:
		print(f'processing a total of {len(loader)} batches'.format(len(loader)))

	mode = 'w'
	for count, data in enumerate(tqdm(loader)):
		with torch.inference_mode():	
			batch = data['img']
			coords = data['coord'].numpy().astype(np.int32)
			batch = batch.to(device, non_blocking=True)
			
			features = model(batch)
			features = features.cpu().numpy().astype(np.float32)

			asset_dict = {'features': features, 'coords': coords}
			save_hdf5(output_path, asset_dict, attr_dict= None, mode=mode)
			mode = 'a'
	
	return output_path

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
loader_kwargs = {'num_workers': 8, 'pin_memory': True} if device.type == "cuda" else {}
model_src = "/home/xuanyu/palgo/core_ins"
out_h5 = "/home/xuanyu/palgo/multi_instance_learning/mpiMIL/res/"
csv_path = 'csv/val.csv'
#参数
model_name = 'resnet50' #uni_v1,conch_v1,uni_v2
target_img_size = 224 #编码器
model, img_transforms = get_encoder(model_name,target_img_size)
model = model.to(device)
model.eval()
work_mpp = 0.5
patch_size = 512
overlap = 0
step_size = patch_size * (1 - overlap)
batch_size = 256
# 读取CSV文件
df = pd.read_csv(csv_path)
print(f"总共需要处理 {len(df)} 个WSI文件")

# 确保输出目录存在
os.makedirs(out_h5, exist_ok=True)
h5_files_dir = os.path.join(out_h5, 'h5_files')
pt_files_dir = os.path.join(out_h5, 'pt_files')
os.makedirs(h5_files_dir, exist_ok=True)
os.makedirs(pt_files_dir, exist_ok=True)

# 批量处理每个WSI文件
success_count = 0
fail_count = 0

with ModelRunner(model_src, version=None, strict_ancestor_alg=False) as runner:
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="处理WSI文件"):
        wsi_path = row['imagePath']
        name = row['slide_id']
        slide_id = row.get('slide_id', f'slide_{idx}')
        
        try:
            print(f"\n[{idx+1}/{len(df)}] 处理文件: {wsi_path}")
            print(f"Slide ID: {slide_id}")
            
            # 1) 运行模型推理
            Image = MpImage(wsi_path)
            scale = Image.mpp / work_mpp
            Annotation = [{'ancestor_alg': '__wholeimage__'}]
            Param = {}
            start = time.time()
            oup = runner.infer(Image, Annotation, Param)  
            infer_time = time.time() - start
            print(f"推理时间: {infer_time:.1f}s")
            

            # 2) 从oup生成patches
            pg = PatchGenerator(wsi_path, name=name)
            coords = pg.process_contours(oup, patch_size=patch_size, step_size=step_size, min_area=16)
            dataset = Whole_Slide_Bag_Mpi(Image, coords, patch_size, scale, img_transforms)
            loader = DataLoader(dataset=dataset, batch_size=batch_size, **loader_kwargs)
            
            # 保存h5文件到h5_files目录
            output_h5_path = os.path.join(h5_files_dir, f"{name}.h5")
            output_file_path = compute_w_loader(output_h5_path, loader=loader, model=model, verbose=1)
            
            Image.close()
            with h5py.File(output_file_path, "r") as file:
                features = file['features'][:]
                print('features size: ', features.shape)
                print('coordinates size: ', file['coords'].shape)

            # 保存pt文件到pt_files目录
            features = torch.from_numpy(features)
            bag_base, _ = os.path.splitext(slide_id)
            pt_path = os.path.join(pt_files_dir, f"{bag_base}.pt")
            torch.save(features, pt_path)
            print(f'成功保存pt文件: {pt_path}')
            success_count += 1        
        except Exception as e:
            print(f"处理文件 {wsi_path} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            fail_count += 1
            continue

print(f"\n处理完成!")
print(f"成功: {success_count} 个文件")
print(f"失败: {fail_count} 个文件")
