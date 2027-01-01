"""
    根据输入的文件名制定对应的pkl 文件
    done 已初步完成
"""
import argparse  # 导入argparse模块
from pathlib import Path
from os import path as osp
import mmengine

def get_pointCloud_info(fileName: str,save_path:str) -> dict:
    data_infos = dict()
    data_infos['metainfo'] = dict(dataset='SemanticKITTI')
    data_list = []

    data_list.append({
                'lidar_points': {
                    'lidar_path':
                    osp.join(save_path,fileName+'.bin'),
                    'num_pts_feats':
                    4
                },
                'pts_semantic_mask_path':
                osp.join(save_path,fileName+'.label'),
                'sample_idx':
                str('1')
            })
    data_infos.update(dict(data_list=data_list))
    return data_infos
def create_semantickitti_info_file(fileName: str,pkl_prefix:str ,save_path: str) -> None:
    save_path = Path(save_path)

    semantickitti_infos_test = get_pointCloud_info(fileName,save_path)
    filename = save_path / f'{pkl_prefix}_infos_test.pkl'
    print(f'SemanticKITTI info val file is saved to {filename}')
    mmengine.dump(semantickitti_infos_test, filename)





# 用来装载参数的容器
parser = argparse.ArgumentParser(description='Point Cloud Segment')
# 给这个解析对象添加命令行参数
parser.add_argument('--fileName', type=str, help='Point Cloud Segment file')

parser.add_argument(
        '--out-dir',
        type=str,
        default='',
        required=False,
        help='output path of pkl')
# parser.add_argument('--absolutePath',type=str,default='',help='absolute path of pkl')
parser.add_argument('--extra-tag', type=str, default='cloudCompare')
args = parser.parse_args()
create_semantickitti_info_file(args.fileName,args.extra_tag, args.out_dir)
