import argparse
import os
import json


class BaseOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser()
        self.initialized = False

    def initialize(self):
        self.parser.add_argument('--multi_gpu', type=bool,default=False,help='whether use multi gpus')
        self.parser.add_argument('--gpu_ids',type=str,default='1',help='gpu id: e.g., 0,1,2...')
        self.parser.add_argument('--RESAMPLE_FACTOR', type=int,default=4,help='resize of the original image')
        self.parser.add_argument('--config', type=str,default='config/config_ete.json',help='config file')
        self.parser.add_argument('--SAVE_PATH', type=str, default='results',help='foldername of saving path')
        self.parser.add_argument('--DATA_PATH', type=str, default='/root/autodl-tmp/oldFUS/data2025', help='foldername of saving path')
        self.parser.add_argument('--testID', type=str, default=None, help='test specific training results by suffix (e.g., 10162028)')

        self.initialized = True

    def parse(self):
        if not self.initialized:
            self.initialize()
        self.opt = self.parser.parse_args()
        self.opt.isTrain = self.isTrain
        self.opt.h5_file_name=None

        args = vars(self.opt)
        # update from config json
        with open(self.opt.config) as f:
            json_dict = json.load(f)

        args.update(json_dict)

        print('----------Option----------')
        for k,v in sorted(args.items()):
            print('%s, %s' %(str(k),str(v)))
            print('\n')
        print('----------Option----------')

        # create saved result path
        from datetime import datetime
        current_time = datetime.now().strftime("%m%d%H%M")
        
        # 获取数据集文件夹名（从DATA_PATH中提取）
        dataset_name = os.path.basename(self.opt.DATA_PATH.rstrip('/'))
        
        if self.opt.inter=='nointer' and self.opt.meta=='nonmeta':
            saved_results = f'Train_{dataset_name}_{self.opt.NUM_EPOCHS}epoch_{self.opt.NUM_SAMPLES}length_{self.opt.MINIBATCH_SIZE_rec}BSize_{current_time}'
        elif self.opt.inter=='iteratively' and self.opt.meta=='meta':
            saved_results = f'Train_{dataset_name}_{self.opt.NUM_EPOCHS}epoch_{self.opt.NUM_SAMPLES}length_{self.opt.MINIBATCH_SIZE_rec}BSize_{current_time}_meta'



        self.opt.SAVE_PATH = os.path.join(os.getcwd(),'models_all/'+saved_results)
        
        if self.opt.train_set == 'loop':
            self.opt.h5_file_name = 'scans_res4.h5'
        elif self.opt.train_set == 'forth':
            self.opt.h5_file_name = 'scans_res4_forth.h5'
        elif self.opt.train_set == 'back':
            self.opt.h5_file_name = 'scans_res4_back.h5'
        elif self.opt.train_set == 'forth_back':
            self.opt.h5_file_name = 'scans_res4_forth_back.h5'
        

        if not os.path.exists(self.opt.SAVE_PATH):
            os.makedirs(self.opt.SAVE_PATH)
        if not os.path.exists(os.path.join(self.opt.SAVE_PATH,'saved_model')):
            os.makedirs(os.path.join(self.opt.SAVE_PATH,'saved_model'))
    

        file_name = os.path.join(self.opt.SAVE_PATH,'config.txt')
        with open(file_name,'a') as opt_file:
            opt_file.write('------------ Options -------------\n')
            for k,v in sorted(args.items()):
                opt_file.write('%s,%s'%(str(k),str(v)))
                opt_file.write('\n')
            opt_file.write('------------ Options -------------\n')
        return self.opt

