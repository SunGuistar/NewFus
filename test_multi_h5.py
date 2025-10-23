import torch,os,csv
from scipy import stats
from utils.visualizer import Visualizer_plot_volume

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from matplotlib import cm
from utils.loader import SSFrameDataset
from options.train_options import TrainOptions
from utils.utils import str2list

from utils.utils_grid_data import *
from utils.utils_meta import *
import sys
sys.path.append(os.getcwd()+'/utils')


opt = TrainOptions().parse()
opt_test = opt

# 删除自动创建的Train_开头文件夹，因为测试脚本不需要创建训练文件夹
if hasattr(opt, 'SAVE_PATH') and 'Train_' in opt.SAVE_PATH:
    import shutil
    if os.path.exists(opt.SAVE_PATH):
        print(f"删除自动创建的Train文件夹: {opt.SAVE_PATH}")
        shutil.rmtree(opt.SAVE_PATH)

# 暂时不创建SummaryWriter，在循环中为每个文件夹创建
# writer = SummaryWriter(os.path.join(opt.SAVE_PATH))
os.environ["CUDA_VISIBLE_DEVICES"]=opt.gpu_ids
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data_pairs = data_pairs_adjacent(opt.NUM_SAMPLES)
data_pairs=torch.tensor(data_pairs)

opt.FILENAME_VAL=opt.FILENAME_VAL+'_seqlen'+str(opt.NUM_SAMPLES)+'_'+opt.split_type+'_'+opt.train_set+'.json'
opt.FILENAME_TEST=opt.FILENAME_TEST+'_seqlen'+str(opt.NUM_SAMPLES)+'_'+opt.split_type+'_'+opt.train_set+'.json'
opt.FILENAME_TRAIN=[opt.FILENAME_TRAIN[i]+'_seqlen'+str(opt.NUM_SAMPLES)+'_'+opt.split_type+'_'+opt.train_set+'.json' for i in range(len(opt.FILENAME_TRAIN))]

# Multi-H5 Dataset Loading Support
def load_multi_h5_dataset(data_path, json_filename, h5_file_names, num_samples=None):
    """Load dataset from multiple H5 files."""
    if isinstance(h5_file_names, str):
        h5_file_names = [h5_file_names]
    datasets = []
    for h5_file_name in h5_file_names:
        try:
            dataset = SSFrameDataset.read_json(data_path, json_filename, h5_file_name, num_samples)
            datasets.append(dataset)
            print(f"  Loaded data from {h5_file_name}: {len(dataset)} samples")
        except Exception as e:
            print(f"  Warning: Failed to load {h5_file_name}: {e}")
            continue
    if not datasets:
        raise ValueError("No valid datasets loaded!")
    combined_dataset = datasets[0]
    for dataset in datasets[1:]:
        combined_dataset = combined_dataset + dataset
    return combined_dataset

# Check if we should use multi-H5 format
dataAll_path = Path(opt.DATA_PATH)
use_dataAll = dataAll_path.exists() and any(dataAll_path.glob("scans_res*_forth.h5"))

if use_dataAll:
    print("=== Using Multi-H5 Format from DATA_PATH directory ===")
    # DATA_PATH already set in base_options, no need to override
    
    # Define H5 file mapping
    h5_mapping = {
        "fold_00": ["scans_res0_forth.h5"],  # Training fold 0
        "fold_01": ["scans_res1_forth.h5"],  # Training fold 1
        "fold_02": ["scans_res2_forth.h5"],  # Training fold 2
        "fold_03": ["scans_res3_forth.h5"],  # Validation fold
        "fold_04": ["scans_res4_forth.h5"],  # Test fold
    }
    
    data_path = opt.DATA_PATH
    
    # Load training data from multiple folds (fold_00, fold_01, fold_02)
    print("Loading Training Data:")
    train_datasets = []
    for i, train_filename in enumerate(opt.FILENAME_TRAIN):
        fold_key = f"fold_{i:02d}"
        h5_files = h5_mapping.get(fold_key, [opt.h5_file_name])
        print(f"  Loading {train_filename} from {h5_files}")
        dataset = load_multi_h5_dataset(data_path, train_filename, h5_files, num_samples=-1)
        train_datasets.append(dataset)
    dset_train_list = train_datasets
    
    # Load validation data (fold_03)
    print("Loading Validation Data:")
    val_h5_files = h5_mapping.get("fold_03", [opt.h5_file_name])
    print(f"  Loading {opt.FILENAME_VAL} from {val_h5_files}")
    dset_val = load_multi_h5_dataset(data_path, opt.FILENAME_VAL, val_h5_files, num_samples=-1)
    
    # Load test data (fold_04)
    print("Loading Test Data:")
    test_h5_files = h5_mapping.get("fold_04", [opt.h5_file_name])
    print(f"  Loading {opt.FILENAME_TEST} from {test_h5_files}")
    dset_test = load_multi_h5_dataset(data_path, opt.FILENAME_TEST, test_h5_files, num_samples=-1)
    
    print(f"Dataset Summary:")
    print(f"  Training folds: {len(dset_train_list)}")
    print(f"  Validation samples: {len(dset_val)}")
    print(f"  Test samples: {len(dset_test)}")
    
else:
    print("=== Using Legacy Single H5 Format ===")
    dset_val = SSFrameDataset.read_json(opt.DATA_PATH,opt.FILENAME_VAL,opt.h5_file_name,num_samples = -1)
    dset_test = SSFrameDataset.read_json(opt.DATA_PATH,opt.FILENAME_TEST,opt.h5_file_name,num_samples = -1)
    dset_train_list = [SSFrameDataset.read_json(opt.DATA_PATH,opt.FILENAME_TRAIN[i],opt.h5_file_name,num_samples = -1) for i in range(len(opt.FILENAME_TRAIN))]
    print("using %s"%opt.h5_file_name)




viridis = cm.get_cmap('viridis', 10)

options = ['generate_reg_volume_data','reconstruction_vlume']

test_folders = 'models_all' # creat a new "models_all" folder, and move the generated folder after python trainXXX.py, into "models_all" folder
csv_name = 'metrics.csv'
fd_name_save = 'results'

# 修改文件夹读取逻辑：读取新格式的Train/Test文件夹
folders = [f for f in os.listdir(os.getcwd()+'/'+test_folders) 
           if (f.startswith('Train_') or f.startswith('Test_')) 
           and not os.path.isfile(os.path.join(os.getcwd()+'/'+test_folders, f))]

# 添加过滤逻辑
if opt.testID:
    print(f"只测试以 {opt.testID} 结尾的文件夹")
    folders = [f for f in folders if f.endswith(opt.testID)]
else:
    # 如果没有指定testID，则只测试结尾ID最大的那个训练文件夹
    if folders:
        # 提取所有文件夹的结尾ID并找到最大的
        train_folders = [f for f in folders if f.startswith('Train_')]
        if train_folders:
            # 提取ID（假设格式为 Train_xxx_xxx_xxx_ID）
            folder_ids = []
            for folder in train_folders:
                parts = folder.split('_')
                if len(parts) >= 2:
                    try:
                        folder_id = parts[-1]  # 最后一个部分作为ID
                        folder_ids.append((folder_id, folder))
                    except:
                        continue
            
            if folder_ids:
                # 按ID排序，取最大的
                folder_ids.sort(key=lambda x: x[0], reverse=True)
                max_id = folder_ids[0][0]
                folders = [f for f in train_folders if f.endswith(max_id)]
                print(f"没有指定testID，自动选择ID最大的训练文件夹: {max_id}")
                print(f"将测试文件夹: {folders}")
            else:
                print("未找到有效的训练文件夹")
                folders = []
        else:
            print("未找到Train_开头的文件夹")
            folders = []

folders = sorted(folders, reverse=True)  # 按名称倒序排列，最新的在前面

print(f"找到 {len(folders)} 个符合条件的文件夹:")
for folder in folders:
    print(f"  - {folder}")


# csv file - 不再创建results文件夹，直接使用新格式文件夹
# 移除results文件夹的创建逻辑，CSV文件将在测试结果文件夹中创建

# 定义CSV头部信息（标准格式）
csv_headers = [
    'file_name',
    'model_name', 
    'global_T_all_points_mm',
    'global_T_R_all_points_mm',
    'global_T_4_points_mm',
    'global_T_R_4_points_mm',
    'local_T_all_points_mm',
    'local_T_4_points_mm'
]

print("----------Testing----------")
print(f"开始批量测试，共 {len(folders)} 个训练文件夹")
for i, sub_fd in enumerate(folders):
    # get paramteters from folder name
    print(f"\n处理文件夹 {i+1}/{len(folders)}: {sub_fd}")
    
    # 从新格式文件夹名称中提取参数
    # 格式：Train_A_Bepoch_Clength_DBSize_E 或 Test_A_Bepoch_Clength_DBSize_E
    parts = sub_fd.split('_')
    if len(parts) >= 6:
        # 提取NUM_SAMPLES（从Clength部分）
        length_part = parts[3]  # Clength
        opt.NUM_SAMPLES = int(length_part.replace('length', ''))
        
        # 固定参数设置
        opt.in_ch_reg = 1  # 固定为1
        opt.ddf_dirc = 'Move'  # 固定为'Move'
        
        print(f'opt.NUM_SAMPLES = {opt.NUM_SAMPLES}')
        print(f'opt.in_ch_reg = {opt.in_ch_reg}')
        print(f'opt.ddf_dirc = {opt.ddf_dirc}')
    else:
        print(f'错误: 无法解析文件夹名称格式: {sub_fd}')
        continue

    # ddf_dirc已经在上面固定设置为'Move'，无需重复设置


    opt.saved_results = os.getcwd()+'/'+test_folders+'/'+sub_fd
    opt.SAVE_PATH = opt.saved_results

    models_all = [f for f in os.listdir(opt.SAVE_PATH+'/saved_model') if f.startswith('best_val_dist') and os.path.isfile(os.path.join(opt.SAVE_PATH+'/saved_model', f))]
    
    if len(models_all)==4:
        # non-meta training models
        models_name = [['best_val_dist_R_T','best_val_dist_R_R'],['best_val_dist_T_T','best_val_dist_T_R']]
    
    elif len(models_all)==8:
        # meta training models
        models_name = [['best_val_dist_R_R_T','best_val_dist_R_R_R'],\
                       ['best_val_dist_R_T_T','best_val_dist_R_T_R'],\
                        ['best_val_dist_T_R_T','best_val_dist_T_R_R'],\
                       ['best_val_dist_T_T_T','best_val_dist_T_T_R']]                 
    
    elif len(models_all)==0:
        # previous trained model
        models_pre = [f for f in os.listdir(opt.SAVE_PATH+'/saved_model') if f.startswith('best_validation') and os.path.isfile(os.path.join(opt.SAVE_PATH+'/saved_model', f))]
        if len(models_pre) ==4:
            models_name = [['best_validation_loss_model','best_validation_loss_model_reg'],\
                           ['best_validation_dist_model','best_validation_dist_model_reg']]
        elif len(models_pre) ==2:
            models_name = [['best_validation_loss_model'],['best_validation_dist_model']]

    else:
        raise('Not implenment')




    for i_m in range(len(models_name)):
        model_name = models_name[i_m]
        # 修改测试结果文件夹命名：使用训练文件夹名，只把Train改为Test
        test_folder_name = sub_fd.replace('Train_', 'Test_')
        saved_folder_test = os.path.join(os.getcwd()+'/'+test_folders+'/'+test_folder_name, str(model_name)+'__TestSet')
        if not os.path.exists(saved_folder_test):
            os.makedirs(saved_folder_test)
    


        # visualizer_scan_train = Visualizer_plot_volume(opt,device, dset_train,model_name,data_pairs,options[1])
        # visualizer_scan_val = Visualizer_plot_volume(opt,device, dset_val,model_name,data_pairs,options[1])
        visualizer_scan_test = Visualizer_plot_volume(opt,device, dset_test,model_name,data_pairs,options[1])

        # test - test set
        print(f"开始测试模型 {model_name}，共 {len(dset_test)} 个测试样本")
        for scan_index in range(len(dset_test)):
            print(f"  处理测试样本 {scan_index + 1}/{len(dset_test)}")
            visualizer_scan_test.generate_volume_data(
                                                        scan_index,
                                                        saved_folder_test,
                                                        based_volume = 'common_volume',# use common volume to reconstruct volume both for registartion use and for final vlulisation use
                                                        
                                                        )
        print(f"模型 {model_name} 测试完成")
        # save value for future use
        metric1 = np.array(visualizer_scan_test.T_Global_AllPts_Dist)[None,...]
        metric2 = np.array(visualizer_scan_test.T_R_Warp_Global_AllPts_Dist)[None,...]
        metric3 = np.array(visualizer_scan_test.T_Global_FourPts_Dist)[None,...]
        metric4 = np.array(visualizer_scan_test.T_R_Warp_Global_FourPts_Dist)[None,...]
        metric5 = np.array(visualizer_scan_test.T_Local_AllPts_Dist)[None,...]
        metric6 = np.array(visualizer_scan_test.T_Local_FourPts_Dist)[None,...]
        
        metrics = np.concatenate((metric1, metric2, metric3, metric4,metric5, metric6), axis=0)

        print(f"保存模型 {model_name} 的测试结果...")
        # 使用新格式文件夹保存文件，不再使用results文件夹
        with open(os.getcwd()+'/'+test_folders+'/'+test_folder_name+'/'+sub_fd + '__' + str(model_name)+'.npy', 'wb') as f:
            np.save(f, metrics)
        
        print(f"写入CSV结果文件...")
        csv_file_path = os.getcwd()+'/'+test_folders+'/'+test_folder_name+'/'+csv_name
        
        # 检查文件是否存在，如果不存在则写入头部
        if not os.path.exists(csv_file_path):
            with open(csv_file_path, 'w', newline='', encoding='UTF8') as f:
                writer = csv.writer(f)
                writer.writerow(csv_headers)
        
        # 计算像素到毫米转换比例（基于校准矩阵）
        PIXEL_TO_MM_X = 0.229389190673828
        PIXEL_TO_MM_Y = 0.220979690551758
        PIXEL_TO_MM_Z = 1.0
        PIXEL_TO_MM_AVG = (PIXEL_TO_MM_X + PIXEL_TO_MM_Y) / 2
        
        # 转换像素值到毫米值
        def convert_pixel_to_mm(pixel_value, is_global=True):
            if is_global:
                return pixel_value * PIXEL_TO_MM_AVG
            else:
                return pixel_value * PIXEL_TO_MM_Z
        
        # 计算各项指标的均值和标准差（转换为毫米）
        global_T_all_mean = convert_pixel_to_mm(np.array(visualizer_scan_test.T_Global_AllPts_Dist).mean(), True)
        global_T_all_std = convert_pixel_to_mm(np.array(visualizer_scan_test.T_Global_AllPts_Dist).std(), True)
        
        global_T_R_all_mean = convert_pixel_to_mm(np.array(visualizer_scan_test.T_R_Warp_Global_AllPts_Dist).mean(), True)
        global_T_R_all_std = convert_pixel_to_mm(np.array(visualizer_scan_test.T_R_Warp_Global_AllPts_Dist).std(), True)
        
        global_T_4_mean = convert_pixel_to_mm(np.array(visualizer_scan_test.T_Global_FourPts_Dist).mean(), True)
        global_T_4_std = convert_pixel_to_mm(np.array(visualizer_scan_test.T_Global_FourPts_Dist).std(), True)
        
        global_T_R_4_mean = convert_pixel_to_mm(np.array(visualizer_scan_test.T_R_Warp_Global_FourPts_Dist).mean(), True)
        global_T_R_4_std = convert_pixel_to_mm(np.array(visualizer_scan_test.T_R_Warp_Global_FourPts_Dist).std(), True)
        
        local_T_all_mean = convert_pixel_to_mm(np.array(visualizer_scan_test.T_Local_AllPts_Dist).mean(), False)
        local_T_all_std = convert_pixel_to_mm(np.array(visualizer_scan_test.T_Local_AllPts_Dist).std(), False)
        
        local_T_4_mean = convert_pixel_to_mm(np.array(visualizer_scan_test.T_Local_FourPts_Dist).mean(), False)
        local_T_4_std = convert_pixel_to_mm(np.array(visualizer_scan_test.T_Local_FourPts_Dist).std(), False)
        
        # 写入CSV数据（标准格式）
        with open(csv_file_path, 'a', newline='', encoding='UTF8') as f:
            writer = csv.writer(f)
            writer.writerow([
                sub_fd,
                str(model_name),
                f"{global_T_all_mean:.2f}±{global_T_all_std:.2f}",
                f"{global_T_R_all_mean:.2f}±{global_T_R_all_std:.2f}",
                f"{global_T_4_mean:.2f}±{global_T_4_std:.2f}",
                f"{global_T_R_4_mean:.2f}±{global_T_R_4_std:.2f}",
                f"{local_T_all_mean:.2f}±{local_T_all_std:.2f}",
                f"{local_T_4_mean:.2f}±{local_T_4_std:.2f}"
            ])
        
        print(f"模型 {model_name} 所有处理完成！")
        
    print(f"文件夹 {sub_fd} 的所有模型测试完成！")

print(f"\n所有测试完成！共处理了 {len(folders)} 个训练文件夹")
print("测试结果已保存到相应的文件夹中")
print("CSV结果文件已更新")


