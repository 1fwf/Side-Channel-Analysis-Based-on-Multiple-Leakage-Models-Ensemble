import os
import numpy as np
import pandas as pd
from utils.traces_dict import TracesDict
from trsfile import trs_open
from h5py import File
from h5py._hl.group import Group
from h5py._hl.dataset import Dataset

def load_trs_to_dict(trs_file_path:str,start_trace:int=None,end_trace:int=None)->TracesDict:
    trs_dict=TracesDict()
    header,traces,param={},[],{}
    with trs_open(trs_file_path, 'r') as trs_file:
        for key, value in trs_file.get_headers().items():
            header[key.name] = value
        trs_n=header['NUMBER_TRACES']
        start_trace = 0 if start_trace is None else min(start_trace,trs_n-1)
        end_trace = trs_n if end_trace is None else min(end_trace,trs_n)
        for i, trace in enumerate(trs_file[start_trace:end_trace]):
            if i==0:
                for key in trace.parameters:
                    param[key]=[]
            for key in trace.parameters:
                param[key].append(trace.parameters[key].value)
            traces.append(np.array(trace.samples))
        description=f'Energy traces data from trs file {trs_file_path}.'
        trs_dict.set_value(header,traces,param)
        trs_dict.set_description(description)
    return trs_dict

def load_hdf5_to_dict(hdf5_file_path:str)->dict:
    with File(hdf5_file_path, 'r') as file:
        def load_group(file, path):
            ans = {}
            for key, item in file[path].items():
                if isinstance(item, Dataset):
                    ans[key] = item[()]
                elif isinstance(item, Group):
                    ans[key] = load_group(file, path + key + '/')
            return ans
        return load_group(file, '/')

def save_dict_to_hdf5(data_dict:dict, hdf5_file_path:str)->bool:
    with File(hdf5_file_path, 'w') as file:
        def save_group(file, path, dic):
            for key, item in dic.items():
                if isinstance(item, dict):
                    save_group(file, path + key + '/', item)
                else:
                    file[path + key] = item
        save_group(file, '/', data_dict)
    return True

def load_csv_to_dict(*csv_file_path:str)->dict:
    def read_one_csv_file(path):
        first_row = pd.read_csv(path, nrows=1, header=None)
        is_header = all(first_row.iloc[0] == range(len(first_row.iloc[0])))
        if is_header:
            data = pd.read_csv(path, skiprows=1, header=None)
        else:
            data = pd.read_csv(path, header=None)
        numpy_array = data.to_numpy()
        return numpy_array.reshape(-1,numpy_array.shape[-1])
    data_dict={}
    for path in csv_file_path:
        file_name=os.path.basename(path)
        key=os.path.splitext(file_name)[0]
        data_dict[key]=read_one_csv_file(path)
    return data_dict

def save_dict_to_csv(data_dict:dict, *csv_file_path:str)->None:
    csv_file_path=list(csv_file_path)
    if len(csv_file_path) < len(data_dict):
        csv_file_path.extend([csv_file_path[-1]] * (len(data_dict) - len(csv_file_path)))
    elif len(csv_file_path) > len(data_dict):
        csv_file_path = csv_file_path[:len(data_dict)]
    for path,(key,value) in zip(csv_file_path,data_dict.items()):
        try:
            df = pd.DataFrame(value)
        except:
            df = pd.DataFrame([value])
        file_name, _ = os.path.splitext(os.path.basename(path))
        path = os.path.join(os.path.dirname(path),f'{file_name}_{key}.csv')
        df.to_csv(path,index=False,header=False)