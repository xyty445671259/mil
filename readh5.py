import h5py

file_path = '/home/xuanyu/palgo/multi_instance_learning/mpiMIL/res/h5_files/B2300090.h5'
with h5py.File(file_path, 'r') as f:
    print(f.keys())
    print(f['coords'].shape)
    print(f['coords'][0])
    print(f['features'])
    print(f['features'].shape)
    # print(f['imgs'].shape)
    # print(f['imgs'][0])