import h5py

file_path = '/home/xuanyu/palgo/multi_instance_learning/mpiMIL/res/1736_HE_S0.h5'
with h5py.File(file_path, 'r') as f:
    print(f.keys())
    print(f['coords'].shape)
    print(f['coords'][0])
    print(dict(f['coords'].attrs))
    # print(f['imgs'].shape)
    # print(f['imgs'][0])