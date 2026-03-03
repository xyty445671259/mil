import numpy as np
import pandas as pd

from torch.utils.data import Dataset
from torchvision import transforms
import cv2
from PIL import Image
import h5py

class Whole_Slide_Bag(Dataset):
	def __init__(self,
		file_path,
		img_transforms=None):
		"""
		Args:
			file_path (string): Path to the .h5 file containing patched data.
			roi_transforms (callable, optional): Optional transform to be applied on a sample
		"""
		self.roi_transforms = img_transforms
		self.file_path = file_path

		with h5py.File(self.file_path, "r") as f:
			dset = f['imgs']
			self.length = len(dset)

		self.summary()
			
	def __len__(self):
		return self.length

	def summary(self):
		with h5py.File(self.file_path, "r") as hdf5_file:
			dset = hdf5_file['imgs']
			for name, value in dset.attrs.items():
				print(name, value)

		print('transformations:', self.roi_transforms)

	def __getitem__(self, idx):
		with h5py.File(self.file_path,'r') as hdf5_file:
			img = hdf5_file['imgs'][idx]
			coord = hdf5_file['coords'][idx]
		
		img = Image.fromarray(img)
		img = self.roi_transforms(img)
		return {'img': img, 'coord': coord}

class Whole_Slide_Bag_FP(Dataset):
	def __init__(self,
		file_path,
		wsi,
		img_transforms=None):
		"""
		Args:
			file_path (string): Path to the .h5 file containing patched data.
			img_transforms (callable, optional): Optional transform to be applied on a sample
		"""
		self.wsi = wsi
		self.roi_transforms = img_transforms

		self.file_path = file_path

		with h5py.File(self.file_path, "r") as f:
			dset = f['coords']
			self.patch_level = f['coords'].attrs['patch_level']
			self.patch_size = f['coords'].attrs['patch_size']
			self.length = len(dset)
			
		self.summary()
			
	def __len__(self):
		return self.length

	def summary(self):
		hdf5_file = h5py.File(self.file_path, "r")
		dset = hdf5_file['coords']
		for name, value in dset.attrs.items():
			print(name, value)

		print('\nfeature extraction settings')
		print('transformations: ', self.roi_transforms)

	def __getitem__(self, idx):
		with h5py.File(self.file_path,'r') as hdf5_file:
			coord = hdf5_file['coords'][idx]
		img = self.wsi.read_region(coord, self.patch_level, (self.patch_size, self.patch_size)).convert('RGB')

		img = self.roi_transforms(img)
		return {'img': img, 'coord': coord}

class Dataset_All_Bags(Dataset):

	def __init__(self, csv_path):
		self.df = pd.read_csv(csv_path)
	
	def __len__(self):
		return len(self.df)

	def __getitem__(self, idx):
		return self.df['slide_id'][idx]


# class Whole_Slide_Bag_Mpi(Dataset):
# 	def __init__(self,
# 		file_path,
# 		wsi,
# 		img_transforms=None):
# 		"""
# 		Args:
# 			file_path (string): Path to the .h5 file containing patched data.
# 			img_transforms (callable, optional): Optional transform to be applied on a sample
# 		"""
# 		self.wsi = wsi
# 		self.roi_transforms = img_transforms

# 		self.file_path = file_path

# 		with h5py.File(self.file_path, "r") as f:
# 			dset = f['coords']
# 			self.patch_size = f['coords'].attrs['patch_size']
# 			self.length = len(dset)
			
# 		self.summary()
			
# 	def __len__(self):
# 		return self.length

# 	def summary(self):
# 		hdf5_file = h5py.File(self.file_path, "r")
# 		dset = hdf5_file['coords']
# 		for name, value in dset.attrs.items():
# 			print(name, value)

# 		print('\nfeature extraction settings')
# 		print('transformations: ', self.roi_transforms)

# 	def __getitem__(self, idx):
# 		with h5py.File(self.file_path,'r') as hdf5_file:
# 			coord = hdf5_file['coords'][idx]
# 		ltrb = (coord[0], coord[1], coord[0]+self.patch_size, coord[1]+self.patch_size)
# 		bgr = self.wsi.read_rect(ltrb)
# 		rgb = cv2.cvtColor(bgr, cv2.COLOR_RGBA2RGB)
# 		patch_pil = Image.fromarray(rgb)  
# 		img = self.roi_transforms(patch_pil)
# 		return {'img': img, 'coord': coord}

class Whole_Slide_Bag_Mpi(Dataset):
	def __init__(self,wsi,coords,patch_size,scale,img_transforms=None):
		"""
		Args:
			wsi: MpImage or openslide object
			coords: list or numpy array of (x, y)
			patch_size: int
			img_transforms: torchvision transforms
		"""
		self.wsi = wsi
		self.coords = coords
		self.patch_size = patch_size
		self.roi_transforms = img_transforms
		self.scale = scale
		self.length = len(coords)

		print(f"Total patches: {self.length}")
		print(f"Patch size: {self.patch_size}")
		print("Transforms:", self.roi_transforms)
			
		# self.summary()
			
	def __len__(self):
		return self.length

	# def summary(self):
	# 	hdf5_file = h5py.File(self.file_path, "r")
	# 	dset = hdf5_file['coords']
	# 	for name, value in dset.attrs.items():
	# 		print(name, value)

	# 	print('\nfeature extraction settings')
	# 	print('transformations: ', self.roi_transforms)

	def __getitem__(self, idx):
		coord = self.coords[idx]
		ltrb = (coord[0], coord[1], coord[0]+self.patch_size, coord[1]+self.patch_size)
		bgr = self.wsi.read_rect(ltrb,scale=self.scale)
		rgb = cv2.cvtColor(bgr, cv2.COLOR_RGBA2RGB)
		patch_pil = Image.fromarray(rgb)  
		img = self.roi_transforms(patch_pil)
		return {'img': img, 'coord': coord}