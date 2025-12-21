import os
import copy
import torch
import random
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
import argparse
from data.movielens import MovieLens1MColdStartDataLoader
from model.deepfm import DeepFactorizationMachineModel
from model.dcn import DeepCrossNetworkModel
from model.warm import FUMS
from model.wd import WideAndDeep

# 定义了实验所需要的所有超参数


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrain_model', default='')  # 预训练模型路径前缀
    # 数据集名称（MovieLens-1M 或 TaobaoAd）
    parser.add_argument('--dataset_name', default='movielens1M')
    parser.add_argument(
        '--dataset_path', default='./datahub/movielens1M/cold_start/emb_warm_split_preprocess_ml-1M.pkl')  # 预处理好的数据文件路径
    # 使用哪种 warm-up 方法（base/fums）
    parser.add_argument('--warmup_model', default='fums')
    parser.add_argument('--bsz', type=int, default=2048)  # Batch size
    parser.add_argument('--shuffle', type=int, default=1)  # 是否打乱数据（1=True）
    parser.add_argument('--model_name', default='deepfm',
                        help='backbone name, we implemented [fm, wd, deepfm, afn, ipnn, opnn, afm, dcn]')
    parser.add_argument('--epoch', type=int, default=1)
    parser.add_argument('--lr', type=float, default=0.001)  # 学习率
    parser.add_argument('--weight_decay', type=float, default=1e-6)  # 权重衰减
    parser.add_argument('--device', default='cuda:0')  # 设备
    parser.add_argument('--save_dir', default='./checkpoint')
    parser.add_argument('--seed', type=int, default=123)  # 随机种子，保证可复现性

    args = parser.parse_args()
    return args
# 将数据用dataloaders传入


def get_loaders(name, device, path, bsz, shuffle):
    if name == 'movielens1M':
        dataloaders = MovieLens1MColdStartDataLoader(
            name, path, device, bsz=bsz, shuffle=shuffle)
    else:
        raise ValueError('unkown dataset name: {}'.format(name))
    return dataloaders

# 获取基础模型


def get_model(name, dl):
    if name == 'wd':
        return WideAndDeep(dl.description, embed_dim=16, mlp_dims=(16, 16), dropout=0.2)
    elif name == 'deepfm':
        return DeepFactorizationMachineModel(dl.description, embed_dim=16, mlp_dims=(16, 16), dropout=0.2)
    elif name == 'dcn':
        return DeepCrossNetworkModel(dl.description, embed_dim=16, num_layers=3, mlp_dims=[16, 16], dropout=0.2)
    return

# 测试函数


def test(model, data_loader, device):
    model.eval()
    labels, scores, predicts = list(), list(), list()
    criterion = torch.nn.BCELoss()
    with torch.no_grad():
        for _, (features, label) in enumerate(data_loader):
            features = {key: value.to(device)
                        for key, value in features.items()}
            label = label.to(device)
            y = model(features)  # 输出是 [0,1] 的概率
            labels.extend(label.tolist())
            scores.extend(y.tolist())
    scores_arr = np.array(scores)
    return roc_auc_score(labels, scores), f1_score(labels, (scores_arr > np.mean(scores_arr)).astype(np.float32).tolist())

# 训练函数


def train(model, data_loader, device, epoch, lr, weight_decay, save_path, log_interval=10, val_data_loader=None):
    # train
    model.train()  # 将模型设置为训练模式
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(params=filter(
        lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    # early_stopper = EarlyStopper(num_trials=2, save_path=save_path)
    for epoch_i in range(1, epoch + 1):
        epoch_loss = 0.0
        total_loss = 0
        print(f"Loader Length: {len(data_loader)}", flush=True)
        print(f"Dataset Length: {len(data_loader.dataset)}", flush=True)
        total_iters = len(data_loader)
        for i, (features, label) in enumerate(data_loader):
            y = model(features)  # 调用deepfm的forward函数
            loss = criterion(y, label.float())
            model.zero_grad()  # 将模型的参数梯度初始化为0
            loss.backward()  # 反向传播计算梯度
            optimizer.step()  # 更新所有参数
            epoch_loss += loss.item()
            total_loss += loss.item()
            if (i + 1) % log_interval == 0:
                print("    iters {}/{} loss: {:.4f}".format(i + 1,
                      total_iters + 1, total_loss/log_interval), end='\r')
                total_loss = 0

        print("Epoch {}/{} loss: {:.4f}".format(epoch_i,
              epoch, epoch_loss/total_iters), " " * 20)
    return

# 预训练deepfm


def pretrain(dataset_name,
             dataset_path,
             bsz,
             shuffle,
             model_name,
             epoch,
             lr,
             weight_decay,
             device,
             save_dir):
    device = torch.device(device)
    # 创建保存模型的位置
    save_dir = os.path.join(save_dir, model_name)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    # 传入数据
    dataloaders = get_loaders(dataset_name, device,
                              dataset_path, bsz, shuffle == 1)
    model = get_model(model_name, dataloaders).to(device)
    save_path = os.path.join(save_dir, 'model.pth')
    print("="*20, 'pretrain {}'.format(model_name), "="*20)
    # deepfm的参数初始化
    model.init()
    # 训练deepfm
    train(model, dataloaders['train_base'], device, epoch, lr,
          weight_decay, save_path, val_data_loader=dataloaders['test'])
    print("="*20, 'pretrain {}'.format(model_name), "="*20)
    print('deepfm训练完成')
    return model, dataloaders

# 评价指标


def base(model,
         dataloaders,
         model_name,
         epoch,
         lr,
         weight_decay,
         device,
         save_dir):
    print("*"*20, "base", "*"*20)
    device = torch.device(device)
    save_dir = os.path.join(save_dir, model_name)
    save_path = os.path.join(save_dir, 'model.pth')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    # data set list
    auc_list = []
    f1_list = []
    dataset_list = ['train_warm_a', 'train_warm_b', 'train_warm_c', 'test']
    for i, train_s in enumerate(dataset_list):
        auc, f1 = test(model, dataloaders['test'], device)
        auc_list.append(auc.item())
        f1_list.append(f1.item())
        print("[base model] evaluate on [test dataset] auc: {:.4f}, F1 socre: {:.4f}".format(
            auc, f1))
        if i < 3:
            model.only_optimize_itemid()
            train(model, dataloaders[train_s], device,
                  epoch, lr, weight_decay, save_path)
    print("*"*20, "base", "*"*20)
    return auc_list, f1_list

# 本文提出的模型FUMS


def fums(model,
         dataloaders,
         model_name,
         epoch,
         lr,
         weight_decay,
         device,
         save_dir):
    print("*"*20, "fums", "*"*20)
    device = torch.device(device)
    save_dir = os.path.join(save_dir, model_name)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, 'model.pth')
    train_base = dataloaders['train_base']  # 读入训练数据
    # train fums
    warm_model = FUMS(model,  # 加载fums模型
                      warm_features=dataloaders.item_features,
                      train_loader=train_base,
                      device=device).to(device)
    warm_model.init_fums()  # 只初始化fums的参数（name里带encoder或decoder）
    # 通过3个loss，更新fums的参数

    def train_fums(dataloader, epoch=1, logger=False):
        warm_model.train()  # 调为训练模式
        criterion = torch.nn.BCELoss()
        # 定义fums的参数和['year', 'title', 'genres', 'count']的embedding
        warm_model.optimizer_fums()
        # 只更新requires_grad是True的参数，lr是学习率， weight_decay是权重衰减
        optimizer = torch.optim.Adam(params=filter(
            lambda p: p.requires_grad, warm_model.parameters()), lr=lr, weight_decay=weight_decay)
        for e in range(epoch):
            # features：2048*11个特征的tensor，这里还不是embedding
            for i, (features, label) in enumerate(dataloader):
                # 调用forward,warm_id_emb和item_id_emb差距loss，AE和CARE分布差距loss，替换id emb后deepfm输出的预测值
                recon_loss, reg_loss, target = warm_model(features)
                main_loss = criterion(target, label.float())  # ctr loss
                loss = main_loss + recon_loss + reg_loss
                warm_model.zero_grad()
                loss.backward()
                optimizer.step()
                if logger and (i + 1) % 10 == 0:
                    print("    iters {}/{} total loss: {:.4f}, ctr loss: {:.4f}, recon loss: {:.4f}, reg loss: {:.4f}".format(
                        i + 1, len(dataloader), loss.item(), main_loss.item(), recon_loss.item(), reg_loss.item()), end='\r')

            print("Epoch {}/{} loss: {:.4f}            ".format(
                e + 1, epoch, loss.item()), end='\r')
        return
    # 用sideinfo得到warm up后的id emb，进行替换，但还没预测

    def warm(is_cold=False):
        train_a = dataloaders['train_warm_a']
        for (features, label) in train_a:  # features：11*1008，每一个元素都是tensor，label：(1008, )的
            # (3953, 16)
            origin_item_id_emb = warm_model.model.emb_layer[warm_model.item_id_name].weight.data
            # warm_item_id_emb = warm_model.warm_item_id_p(features, is_cold) # 这是zb自己改的
            # (1008, 16)，warm up后的id emb。把feature输入fums的Encoder，得到z后，和count连起来输入Deconder
            warm_item_id_emb = warm_model.warm_item_id_p(features)
            indexes = features[warm_model.item_id_name].squeeze()  # (1008, 16)
            origin_item_id_emb[indexes, ] = warm_item_id_emb  # 替换

    train_fums(train_base, epoch=1, logger=True)
    warm(is_cold=True)
    # test by steps
    print("*"*20, "fums", "*"*20)
    dataset_list = ['train_warm_a', 'train_warm_b', 'train_warm_c', 'test']
    auc_list = []
    f1_list = []
    # 验证效果
    for i, train_s in enumerate(dataset_list):
        # 计算测试集的效果
        # deepfm计算auc(上面的warm函数已经替换了id emb)
        auc, f1 = test(warm_model.model, dataloaders['test'], device)
        auc_list.append(auc.item())
        f1_list.append(f1.item())
        print("[fums] evaluate on [test dataset] auc: {:.4f}, F1 score: {:.4f}".format(
            auc, f1))
        # warm up阶段
        print("#" * 10, dataset_list[i], '#' * 10)
        train_s = dataset_list[i]
        # warm up过程
        if i < len(dataset_list) - 1:
            warm_model.model.only_optimize_itemid()  # deepfm的参数更新设置为：只更新item_id
            train(warm_model.model, dataloaders[train_s], device,
                  epoch, lr, weight_decay, save_path)  # 训练更新deepfm的参数
            train_fums(dataloaders[train_s], epoch=1,
                       logger=False)  # 训练更新fums的参数
            warm()  # 替换
    print("*"*20, "fums", "*"*20)
    return auc_list, f1_list

# 运行


def run(model, dataloaders, args, model_name, warm):
    if warm == 'base':
        print('base')
        auc_list, f1_list = base(model, dataloaders, model_name, args.epoch,
                                 args.lr, args.weight_decay, args.device, args.save_dir)
    elif warm == 'fums':
        print('fums')
        auc_list, f1_list = fums(model, dataloaders, model_name, args.epoch,
                                 args.lr, args.weight_decay, args.device, args.save_dir)
    return auc_list, f1_list


if __name__ == '__main__':
    args = get_args()
    if args.seed > -1:  # 固定随机种子
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
    res = {}
    print(args.model_name)
    torch.cuda.empty_cache()
    # 1.预训练一个deepfm模型（可以换其他模型，我实现了3~4个）
    model, dataloaders = pretrain(args.dataset_name, args.dataset_path, args.bsz, args.shuffle, args.model_name,
                                  args.epoch, args.lr, args.weight_decay, args.device, args.save_dir)
    # 2.用fums的方式进行优化
    avg_auc_list = []
    avg_f1_list = []
    for i in range(1):
        model_v = copy.deepcopy(model).to(args.device)  # 深拷贝deepfm
        auc_list, f1_list = run(
            model_v, dataloaders, args, args.model_name, args.warmup_model)  # fums，并计算评价指标
        avg_auc_list.append(np.array(auc_list))
        avg_f1_list.append(np.array(f1_list))
    avg_auc_list = list(np.stack(avg_auc_list).mean(axis=0))
    avg_f1_list = list(np.stack(avg_f1_list).mean(axis=0))
    print(avg_auc_list)
    print(avg_f1_list)
