# -*- coding: utf-8 -*-
"""
This modules stores functions to process input data and results.
"""
#import os, sys
#sys.path.insert(0,os.path.pardir)
import numpy as np
import pandas as pd

#This function reads in congestion data and adds forecasts
def create_data(run, sysop, runset):
    """Include data check to ensure that no data is overwritten"""
    #No merging of load data because load is assumed to be 0
    try:
        #T is important for "no CPP"-baseline
        df_data = pd.read_csv(runset.folder+'/data_'+str(sysop.T)+'.csv',index_col=[0])
        df_data.index = df_data.index.astype(int)
        if len(sysop.df_sys) == (len(df_data)+sysop.period):
            print('Data could be created from csv')
            #Will throw an error if forecast rule is changed from opt -> TS
            return df_data
    except:
        print('Data could NOT be created from csv')
    #Recreate data
    df_data = sysop.df_sys
    df_data = df_data.reset_index(level=[0])
    df_data.index = df_data.index.astype(int)
    #Include forecasts
    if sysop.exp == 'optimal':
        print('No forecast for optimal SO expectations')
    elif sysop.exp == 'TS':
        create_optforecast(df_data, sysop)
    else:
        print('No such forecast as '+sysop.exp)
    df_data = df_data.iloc[sysop.period:]
    return df_data

def create_optforecast(df_data,sysop):
    newcolumn = sysop.exp + '_' + str(sysop.T)
    if not newcolumn in list(df_data):
        df_data[newcolumn] = df_data['Congestion'].shift(sysop.T)
    return df_data
