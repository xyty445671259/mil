# mil

1.python ftext.py

    用于抽特征，最终会保留pt跟h5.pt用于训练，h5用来测试（就是专门用来测试训练的这批数据的效果，只是一些指标。 生成热力图的时候可以找h5,找pt，也可以从0开始推。看情况要不要删掉哪个了。）

    主要是csv文件。用于抽特征，训练，还有推理

    这里用于训练的重叠程度直接为0就行。如果在训练期间用这个函数抽特征，再考虑overlap，想要平滑还是要95%重叠，75%即便用了高斯平滑这些还是有些块状效应的

2.python create_splits_seq.py  --task cqxq --k 5

 划分K折,必做。而且这里要注意类别的数量，如果类别不平衡的话可能测试集或者验证集没有这个类别，训练会报错。

3.CUDA_VISIBLE_DEVICES=0 python main.py --drop_out 0.25 --early_stopping --lr 2e-4 --k 5 --exp_code task_3 --weighted_sample --bag_loss ce --inst_loss svm --task cqxq  --model_type clam_sb --log_data --subtyping --data_root_dir res --embed_dim 1024

训练，需要自己定义arg_task, 注意dataloader里有个patient_strat。因为不同的患者可能有不同的wsi，如果为false，就允许这些wsi进入不同的集合里。不过我看他默认都是false，严谨来说，同一个患者的不同slide应该在同一个集合里。

另外需要强调的是，多分类任务可能跟我们之前了解的不太一样。这里的多分类，是一个患者有不同的wsi，这些wsi属于不同的类别。所以训练的时候有一个--subtyping。 具体可见csv中的subtypingdummy。而这个参数会影响loss的计算方式。 多分类任务的csv也参照那个做就行，我这里就没搞了。

modeltype默认sb就行，mb就是参数量更大点

4.CUDA_VISIBLE_DEVICES=0 python eval.py   --k 5   --models_exp_code task_3_s1   --save_exp_code task_3_s1   --task cqxq   --model_type clam_sb   --results_dir results   --data_root_dir res/   --embed_dim 1024

纯指标。 save_exp_code 我训练完后产生的文件夹。    没改，原封不动

5.python heatmap.py --config config_cqxq.yaml

    主要控制overlap，0.95是最平滑的，我这里没存，目前这个代码没有问题。重庆新桥的样本我就没跑，我这个机子95%一张图要好久。 512还是256的patchsize看上去都差不多。  然后这里控制是8g，有的图太大，我32g内存都爆掉了。

   还有个现象是svs好像会比tif小一点，用pyopenslide去把tif转成svs，会少掉40mb（某些图，没有大规模测试）

   提及这个现象是复刻clam原来的代码的时候，直接用tif读，他会有各种tag报错。也有可能是tif实在是太大了。

  反正这里面有三种模式，一个直接读h5（这个可以用步骤1来抽，多卡的话不耽误时间，边训练边抽。 也可以直接读pt。如果pt跟h5都没有，就直接从头开始抽再推理。 ）  最后会生成一个csv，里面会存各个类别的概率。 看有没有需要，不需要就删掉
