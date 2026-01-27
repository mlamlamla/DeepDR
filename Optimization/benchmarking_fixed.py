import pandas as pd
import numpy as np
import sys
import time
from Classes.load import Load
from Classes.sysop import SysOp
from Classes.runset import RunSet
import tools as tools
from el_optimization import initialize_el, get_env_dict
import sto_optimization as stoO
import lp_optimization as lpO

from benchmarking import get_R_givenpolicy

import math

def grid_search(df_results, results, settings,run,run_input,scenario,ind, list_prices, ref_ind_code='00_0074'):
    # Get weights
    ind_code = "{:02d}".format(int(scenario)) + '_' + "{:04d}".format(int(ind))

    # Get framework prices
    try:
        df_data_noDR = pd.read_csv(results + '/' + ref_ind_code + '_df_data_noDR.csv', index_col=[0])
    except:
        print('Use 10_main.py to create reference file: ' + ref_ind_code + '_df_data_noDR.csv')
        print('Copy file from 10_main.py result folder to '+results+': '+results + '/' + ref_ind_code + '_df_data_noDR.csv')
        return
    p_noDR =  df_data_noDR['Price'].mean() # no DR
    av_R_noDR = df_data_noDR['Rewards'].mean()
    df_rewards = pd.DataFrame(index=[p_noDR], columns=['R'], data=av_R_noDR)
    T = settings['T']

    # Coarse grid
    for p_inner in list_prices:
        print(p_inner)
        R = evaluate_p(results, settings,run,run_input,scenario,ind, df_data_noDR, p_inner, T, ref_ind_code)
        df = pd.DataFrame(index=[p_inner], columns=['R'], data=R)
        df_rewards = df_rewards.append(df)

    df_rewards.to_csv(results + '/' + ind_code + '_online_gridsearch.csv')
    return

def evaluate_p(results, settings,run,run_input,scenario,ind,df_data_noDR,p_inner,T,ref_ind_code):
    # Inputs
    t0 = time.time()

    # Label for file saving
    ind_code = "{:02d}".format(int(scenario)) + '_' + "{:04d}".format(int(ind))

    """Unpack settings"""

    runset = RunSet(mpc=24, folder=results, use_olddir=True, rpl_files=True)

    # Load characteristics
    dict_load = tools.list_flextypes('Input_Data/' + settings['flex_file'])
    load = Load(ID=settings['Load_ID'], exp=settings['exp'],
                prob=settings['Load_prob'])  # '00' flexibly adapts a zero load profile to SysOp data

    # System characteristics
    inel_share = settings['inel_share']
    congestion_type = 'L'  # load reduction only
    C_share = settings['C_share']  # if C_share = 999, wholesale market scenario/no congestion

    # Characteristics of DR policy
    min_price = 1.0
    max_price = settings['max_price']  # max DR price
    sysop = SysOp(data=None, p=np.ones((1, 0)), T=T, exp=settings['SO_exp'], period=24,
                  DRtype='L', min_price=min_price, max_price=max_price)  # hard-coded L for load reduction
    prob_for = settings['prob_correctevent']  # forecasting quality
    penalty = settings['penalty']
    penalty_0 = settings['penalty_0']

    """Find optimal ToU policy"""

    df_data = pd.read_csv('Input_Data/' + run_input + '_' + ref_ind_code + '_test.csv', index_col=[0]) #.loc[:(settings['no_periods'] +24)]
    df_data['Rewards'] = 0.0 #reset
    df_data['Price'] = 1.0  # reset
    av_R_inner, a, b, c, d, df_data_inner, df_load_inner = get_R_givenpolicy(df_data,df_data_noDR,runset,sysop,prob_for,p_inner,load,dict_load,congestion_type,penalty,penalty_0,settings,no_periods=settings['no_periods'])

    df_data_inner = df_data_inner.loc[:(settings['no_periods']-1)] #be
    df_data_inner = df_data_inner.merge(df_load_inner,left_index=True,right_index=True)
    df_data_inner.to_csv(results+'/'+ind_code+'_df_data_online_'+str(p_inner)+'.csv')

    return av_R_inner
