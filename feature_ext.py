from models import get_encoder
import torch
import numpy as np
from tqdm import tqdm
from utils.file_utils import save_hdf5
from torch.utils.data import DataLoader
from dataset_modules.dataset_h5 import Whole_Slide_Bag_Mpi
import os
import argparse
import time
import h5py
from mpAI.common import *
import pandas as pd

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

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



parser = argparse.ArgumentParser(description='Feature Extraction')
parser.add_argument('--data_h5_dir', type=str, default=None)
parser.add_argument('--csv_path', type=str, default=None)
parser.add_argument('--feat_dir', type=str, default=None)
parser.add_argument('--model_name', type=str, default='resnet50', choices=['resnet50', 'uni_v1', 'conch_v1'])
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--no_auto_skip', default=False, action='store_true')
parser.add_argument('--target_patch_size', type=int, default=224)
parser.add_argument('--vis', type=int, default=2, choices=[0, 1, 2], 
					help='保存模式: 0=只保存.pt, 1=只保存.h5, 2=两种都保存')
args = parser.parse_args()


if __name__ == '__main__':

    print('Initializing dataset...')
    df = pd.read_csv(args.csv_path)

    if 'imagePath' not in df.columns or 'slide_id' not in df.columns:
        raise ValueError("CSV 文件必须包含 'imagePath' 和 'slide_id' 列")

    # output dirs
    pt_dir = os.path.join(args.feat_dir, 'pt_files')
    h5_dir = os.path.join(args.feat_dir, 'h5_files')
    os.makedirs(pt_dir, exist_ok=True)
    os.makedirs(h5_dir, exist_ok=True)

    # vis mode
    save_pt = args.vis in [0, 2]
    save_h5 = args.vis in [1, 2]

    # model
    model, img_transforms = get_encoder(
        args.model_name,
        target_img_size=args.target_patch_size
    )
    model = model.to(device)
    model.eval()

    loader_kwargs = {'num_workers': 8, 'pin_memory': True} if device.type == "cuda" else {}
    total = len(df)

    for idx, row in tqdm(df.iterrows(), total=total, desc='Extracting features'):

        slide_id = row['slide_id']
        image_path = row['imagePath']

        bag_name = slide_id + '.h5'
        src_h5_path = os.path.join(args.data_h5_dir, bag_name)
        out_h5_path = os.path.join(h5_dir, bag_name)
        out_pt_path = os.path.join(pt_dir, slide_id + '.pt')

        print(f'\n[{idx + 1}/{total}] Processing: {slide_id}')

        # ---------- auto skip ----------
        if not args.no_auto_skip:
            if save_pt and not save_h5 and os.path.exists(out_pt_path):
                print(f'Skipped (pt exists): {slide_id}')
                continue
            if save_h5 and not save_pt and os.path.exists(out_h5_path):
                print(f'Skipped (h5 exists): {slide_id}')
                continue
            if save_pt and save_h5 and os.path.exists(out_pt_path) and os.path.exists(out_h5_path):
                print(f'Skipped (pt & h5 exist): {slide_id}')
                continue

        wsi = None
        time_start = time.time()

        try:
            # ---------- load WSI ----------
            wsi = MpImage(image_path)

            dataset = Whole_Slide_Bag_Mpi(
                file_path=src_h5_path,
                wsi=wsi,
                img_transforms=img_transforms
            )

            loader = DataLoader(
                dataset=dataset,
                batch_size=args.batch_size,
                **loader_kwargs
            )

            # ---------- feature extraction ----------
            output_file_path = compute_w_loader(
                out_h5_path,
                loader=loader,
                model=model,
                verbose=1
            )

            print(f'Feature extraction finished in {time.time() - time_start:.1f}s')

            # ---------- save pt ----------
            if save_pt:
                with h5py.File(output_file_path, 'r') as f:
                    features = torch.from_numpy(f['features'][:])
                    print('features shape:', features.shape)
                    print('coords shape:', f['coords'].shape)

                torch.save(features, out_pt_path)
                print(f'Saved pt: {out_pt_path}')

            # ---------- remove h5 if not needed ----------
            if not save_h5:
                os.remove(output_file_path)
                print(f'Removed temporary h5: {output_file_path}')

        except Exception as e:
            print(f'Error processing {slide_id}: {e}')
            traceback.print_exc()
            continue

        finally:
            if wsi is not None:
                try:
                    wsi.close()
                except:
                    pass