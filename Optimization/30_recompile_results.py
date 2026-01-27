# Compiles results produced by 10_main.py
# Result will be used in 61_Figures_and_tables.ipynb

import pandas as pd
pd.options.mode.chained_assignment = None  # default='warn'
import numpy as np
import os
from tqdm import tqdm

# Specify run
run = 'paper_240630_AugHighSto'

# Date of compilation
sep_eval = '260120'

# Local file
file = 'Input_Data/'+run+'.csv'
df_settings = pd.read_csv(file,index_col=[0])

# Results
result_path = 'Results_' + run

# Columns of result file
cols = ['id'] + df_settings.columns.to_list() + ['alpha','beta','time[min]','e_conv']
cols += ['off_peak_price']
cols += ['av_R_noDR','av_R_noDR_proc','av_R_noDR_cong','av_R_noDR_CS']
cols += ['av_R_ToU_fixed','p_ToU_fixed','av_R_ToU_fixed_proc','av_R_ToU_fixed_cong','av_R_ToU_fixed_CS']
cols += ['av_R_ToUopt','p_ToUopt']
cols += ['av_R_opt','av_R_opt_proc','av_R_opt_cong','av_R_opt_CS','p_opt_mean','av_R_param_corr'] # out: av_R_param

# Restart from old results file
try:
    df_results_new = pd.read_csv(result_path + '/df_results_compiled_'+sep_eval+'.csv',index_col=[0])
    print('Loaded old results file')
    print(len(df_results_new))
except:
    df_results_new = pd.DataFrame(columns=cols)
    print('Create new results file')

# Compile
for i in tqdm(df_settings.index):
    for sc in range(20):
        ind = "{:02d}".format(sc) + '_' + "{:04d}".format(i)
        if not ind in df_results_new['id'].to_list():
            try:
                df_noDR = pd.read_csv(result_path + '/' + ind + '_df_data_noDR.csv',index_col=[0]).loc[0:2160]
                #off peak price for normalization
                cost_off = df_noDR.loc[df_noDR['event_ToU'] == 0]['cost'].sum()
                energy_off = df_noDR.loc[df_noDR['event_ToU'] == 0]['seasonal_load'].sum()
                off_peak_price = cost_off / energy_off
                # No DR
                av_R_noDR = df_noDR['Rewards'].mean()
                av_R_noDR_proc = df_noDR['R_proc'].mean()
                av_R_noDR_cong = df_noDR['R_cong'].mean()
                av_R_noDR_CS = df_noDR['R_CS'].mean()
                # ToU fixed
                try:
                    df_fixed_policy = pd.read_csv(result_path + '/' + ind + '_df_data_ToU_fixed_smart.csv',index_col=[0]).loc[0:2160]
                    av_R_ToU_fixed = df_fixed_policy['Rewards'].mean()
                    p_ToU_fixed = df_fixed_policy['Price'].max()
                    av_R_ToU_fixed_proc = df_fixed_policy['R_proc'].mean()
                    av_R_ToU_fixed_cong = df_fixed_policy['R_cong'].mean()
                    av_R_ToU_fixed_CS = df_fixed_policy['R_CS'].mean()
                except:
                    av_R_ToU_fixed = np.nan
                    p_ToU_fixed = np.nan
                    av_R_ToU_fixed_proc = np.nan
                    av_R_ToU_fixed_cong = np.nan
                    av_R_ToU_fixed_CS = np.nan
                # ToU opt
                try:
                    df_fixed_policy = pd.read_csv(result_path + '/' + ind + '_ToU_gridsearch_smart.csv',index_col=[0])
                    p_ToU_opt = df_fixed_policy.loc[df_fixed_policy['R'] == df_fixed_policy['R'].max()].index[0]
                    av_R_ToU_opt = df_fixed_policy['R'].max()
                except:
                    av_R_ToU_opt = np.nan
                    p_ToU_opt = np.nan
                # opt policy
                df_opt_policy = pd.read_csv(result_path + '/' + ind + '_df_data_optpolicy.csv',index_col=[0]).loc[0:2160]
                av_R_opt = df_opt_policy['Rewards'].mean()
                av_R_opt_proc = df_opt_policy['R_proc'].mean()
                av_R_opt_cong = df_opt_policy['R_cong'].mean()
                av_R_opt_CS = df_opt_policy['R_CS'].mean()
                p_mean = df_opt_policy.loc[df_opt_policy['event'] == 1]['Price'].mean()
                # param
                label = 'DRL'
                sub_i = 2160
                try:
                    df_param_policy = pd.read_csv(result_path + '/' + ind + '_df_data_optpolicy_paramopt_DRL_2160_corr2.csv', index_col=[0]).loc[0:2160]
                    av_R_param = df_param_policy['Rewards'].mean()
                except:
                    av_R_param = np.nan

                # Save
                run_id = int(ind.split('_')[1])
                left_side = df_settings.loc[run_id].to_list()
                right_side = [-1.0,-1.0,-1.0,-1.0]
                right_side += [off_peak_price]
                right_side += [av_R_noDR,av_R_noDR_proc,av_R_noDR_cong,av_R_noDR_CS]
                right_side += [av_R_ToU_fixed,p_ToU_fixed,av_R_ToU_fixed_proc,av_R_ToU_fixed_cong,av_R_ToU_fixed_CS]
                right_side += [av_R_ToU_opt,p_ToU_opt]
                right_side += [av_R_opt,av_R_opt_proc,av_R_opt_cong,av_R_opt_CS,p_mean]
                right_side += [av_R_param]
                df = pd.DataFrame(columns=cols,data=[[ind]+left_side+right_side])
                try:
                    df_results_new = pd.concat([df_results_new, df])
                    df_results_new.to_csv(result_path + '/df_results_compiled_'+sep_eval+'.csv')
                except:
                    df_results_new = df.copy()
            except:
                print(str(ind) + ' not found')

df_results_new.to_csv(result_path + '/df_results_compiled_'+sep_eval+'.csv')
print('Saved as ' + result_path + '/df_results_compiled_'+sep_eval+'.csv')
