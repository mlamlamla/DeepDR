# -*- coding: utf-8 -*-
"""
Defines class system operations
"""
import sys
import pandas as pd

#System profile includes electricity prices and congestion events
def gen_sysprofile(file):
    try:
        if file:
            print('Input_Data/'+file+'.csv')
            df_data = pd.read_csv('Input_Data/'+file+'.csv')
            df_data.dropna(how='all',inplace=True)
            df_data['Congestion'] = df_data['Congestion'].astype(int)
            df_data = df_data.dropna(axis=0)
            df_data.set_index(['Time','Hour'], inplace=True)
            return df_data
        else:
            return None
    except:
        sys.exit('No such SO file')
        
class SysOp():
    def __init__(self, data, p, T, exp, prob=None, df_sys=None, DRtype='L', period=24, perc=1.0, penalty=1.0,prob00=0.5,prob11=0.5,min_price=1.0,max_price=1.5):
        self.data = data
        self.p = p #ordered price set
        self.T = T
        self.period = period
        self.exp = exp #'optimal' or 'TS' for times series
        self.prob = prob
        self.prob00 = prob00
        self.prob11 = prob11
        self.DRtype = DRtype
        self.min_price = min_price
        self.max_price = max_price
        if data:
            self.df_sys = gen_sysprofile(data)
        self.perc = perc
        self.penalty = penalty

    def to_string(self):
        return 'SysOp(data='+str(self.data)+',p='+str(self.p)+',F='+str(self.F)+',t='+str(self.t)+',exp='+str(self.exp)+')'