from typing import Union, Sequence
import numpy as np
from trsfile import Header

class TracesDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.__inner_flag__=True
        self['HEADER'],self['TRACES'],self['PARAM']= {},np.array([[]]),{}
        if len(args) == 1 and isinstance(args[0], dict):
            old_dict = args[0]
            if 'HEADER' in old_dict and 'TRACES' in old_dict and 'PARAM' in old_dict:
                self.set_value(old_dict['HEADER'],old_dict['TRACES'],old_dict['PARAM'])
        if 'HEADER' in kwargs and 'TRACES' in kwargs and 'PARAM' in kwargs:
            self.set_value(kwargs['HEADER'],kwargs['TRACES'],kwargs['PARAM'])
        self.__inner_flag__=False

    def __setitem__(self, key:str, value:Union[dict,Sequence,np.ndarray]):
        if not self.__inner_flag__:
            raise RuntimeError("Please setting item through the method 'set_value' or 'append_value'!")
        if key not in ['HEADER', 'TRACES','PARAM']:
            raise KeyError("Only keys 'HEADER', 'TRACES' and 'PARAM' are allowed!")
        if key=='HEADER':
            if not isinstance(value,dict):
                raise ValueError("'HEADER' must a dict type!")
            invalid_header_key = []
            for k in value:
                if k not in Header.__members__.keys():
                    invalid_header_key.append(k)
            if len(invalid_header_key) > 0:
                raise ValueError(f"Conclude invalid header key:{invalid_header_key}!")
        elif key=='TRACES':
            if not isinstance(value, np.ndarray):
                value=np.atleast_2d(value)
            if value.ndim!=2:
                raise ValueError("Value must be a two-dimensional array!")
        else:
            if not isinstance(value,dict):
                raise ValueError("'PARAM' must a dict type!")
            for k in value:
                if not isinstance(value[k], np.ndarray):
                    value[k]=np.atleast_2d(value[k])
                if value[k].ndim != 2:
                    raise ValueError(f"{value[k]} must be a two-dimensional array!")
                if value[k].shape[0]!=self['TRACES'].shape[0]:
                    raise ValueError(f"{value[k]} must be a two-dimensional array!")
        super().__setitem__(key, value)

    def set_value(self,header:dict=None,traces:Union[Sequence,np.ndarray]=None,param:dict=None)->None:
        try:
            self.__inner_flag__=True
            if isinstance(header,dict):
                self.__setitem__("HEADER",header)
            if traces is not None:
                trs_len=np.atleast_2d(traces).shape[0]
                for key in param:
                    if np.atleast_2d(param[key]).shape[0]!=trs_len:
                        raise ValueError('Please ensure the quantity of items in traces and param is same!')
                self.__setitem__("TRACES",traces)
            if isinstance(param,dict):
                self.__setitem__("PARAM",param)
        finally:
            self.__inner_flag__ = False

    def append_value(self,traces:Union[Sequence,np.ndarray],param:dict,header:dict=None)->None:
        try:
            trs_len=np.atleast_2d(traces).shape[0]
            for key in param:
                if np.atleast_2d(param[key]).shape[0]!=trs_len:
                    raise ValueError('Please ensure the quantity of items in traces and param is same!')
            self.__inner_flag__=True
            self["TRACES"]=np.vstack((self['TRACES'],np.atleast_2d(traces)))
            for key in self['PARAM']:
                self['PARAM'][key]=np.vstack((self['PARAM'][key],np.atleast_2d(param[key])))
            if isinstance(header,dict):
                header_new=dict(self['HEADER'])
                header_new.update(header)
                self.__setitem__("HEADER", header_new)
            self["HEADER"]['NUMBER_TRACES']=self['TRACES'].shape[0]
        finally:
            self.__inner_flag__ = False

    def set_description(self,description:str,append:bool=True)->None:
        try:
            self.__inner_flag__=True
            header=self['HEADER']
            if not 'DESCRIPTION' in header:
                header['DESCRIPTION']=''
            if append:
                header['DESCRIPTION']+=description
            else:
                header['DESCRIPTION'] = description
            self.__setitem__("HEADER", header)
        finally:
            self.__inner_flag__=False

    def __getitem__(self, index:Union[str,int,slice])->Union['TracesDict',dict,np.ndarray]:
        if isinstance(index,str):
            return super().__getitem__(index)
        if isinstance(index,int):
            header=dict(self['HEADER'])
            header['NUMBER_TRACES']=1
            trace=np.array([self['TRACES'][index]],self['TRACES'].dtype)
            param={}
            for key in self['PARAM']:
                param[key]=np.array([self['PARAM'][key][index]],self['PARAM'][key].dtype)
            return TracesDict(HEADER=header,TRACES=trace,PARAM=param)
        if isinstance(index,slice):
            start = index.start if index.start is not None else 0
            stop = index.stop if index.stop is not None else self['TRACES'].shape[0]
            step = index.step
            if step is None:
                step=1 if start<=stop else -1
            if start < 0 or stop > self['TRACES'].shape[0]:
                raise IndexError("Slice out of range!")
            header = dict(self['HEADER'])
            header['NUMBER_TRACES'] = stop-start
            traces=[]
            param = {}
            for key in self['PARAM']:
                param[key]=[]
            for i in range(start, stop, step):
                traces.append(self['TRACES'][i])
                for key in self['PARAM']:
                    param[key].append(self['PARAM'][key][i])
            traces=np.array(traces,self['TRACES'].dtype)
            for key in self['PARAM']:
                param[key]=np.array(param[key],self['PARAM'][key].dtype)
            return TracesDict(HEADER=header,TRACES=traces,PARAM=param)

    def __delitem__(self, index:Union[str,int,slice])->None:
        trs_len=self['TRACES'].shape[0]
        try:
            self.__inner_flag__=True
            if isinstance(index,str):
                raise NotImplementedError("Deleting keys is not allowed!")
            elif isinstance(index,int):
                if index<0 or index>=self['TRACES'].shape[0]:
                    raise ValueError(f'delete index is out of range [0,{trs_len})!')
                self['TRACES'] = np.delete(self['TRACES'], index, axis=0)
                for key in self['PARAM']:
                    self['PARAM'][key] = np.delete(self['PARAM'][key], index, axis=0)
                self['HEADER']['NUMBER_TRACES']-=1
            elif isinstance(index,slice):
                start = max(index.start,0) if index.start is not None else 0
                stop = min(index.stop,trs_len) if index.stop is not None else trs_len
                if start>stop:
                    start,stop=stop,start
                self['TRACES'] = np.vstack((self['TRACES'][:start], self['TRACES'][stop:]))
                for key in self['PARAM']:
                    self['PARAM'][key] = np.vstack((self['PARAM'][key][:start], self['PARAM'][key][stop:]))
                self['HEADER']['NUMBER_TRACES'] -= (stop-start)
        finally:
            self.__inner_flag__=False

    def __len__(self)->int:
        return self['TRACES'].shape[0]

if __name__ == '__main__':
    for i in Header.__members__.keys():
        print(i)