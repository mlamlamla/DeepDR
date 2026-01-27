# -*- coding: utf-8 -*-
"""
Created on Mon Oct 15 18:19:25 2018

@author: MLA
"""
import sys, os
import numpy as np
import pandas as pd
from Classes.flexloadtypes import Storage, Interruptible, Shiftable, Elastic
import random
from scipy import signal
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.ar_model import AutoReg, ar_select_order
from statsmodels.tsa.arima.model import ARIMA

M = 100000
prec = 6

# import CAToU_SARSA as CAToU
# def create_sub_dict_loads(flex_file,dict_load,n,el_share,sto_share,penalty,max_load,max_sto,p_array):
#     for i in range(1,n+1):
#         sub_dict_load = {key: value[:] for key, value in dict_load.items()}
#         for key in sub_dict_load:
#             if not key == 'list_lp':
#                 list_flex = sub_dict_load[key]
#                 no_flex = int(round(0.2*i*len(list_flex),0))
#                 sub_dict_load[key] = random.sample(list_flex, no_flex)
        
#         for el in sub_dict_load['list_sto']+sub_dict_load['list_el']+sub_dict_load['list_lp']:
#             file = open(flex_file.split('.')[0]+'_sub'+str(i)+'.txt','a')
#             file.write( el.to_string()+'\n') 
#             file.close() 
#     #Prepare scenarios
#     #Full portfolio
#     df_thresholds = pd.DataFrame(columns=['flex_file','noDR_SOcosts', 'opt_SOcosts', 'alpha', 'beta'])
#     noDR_SOcosts, opt_SOcosts, alpha, beta = CAToU.get_benchmark(dict_load,el_share,sto_share,penalty,max_load,max_sto,p_array)
#     df_thresholds = df_thresholds.append(pd.DataFrame(columns=['flex_file','noDR_SOcosts', 'opt_SOcosts', 'alpha', 'beta'],data=[['flex_load_SHNetzHS_190517.txt',noDR_SOcosts, opt_SOcosts, alpha, beta]]))
#     #Sub-portfolios
#     for i in range(1,n):
#         sub_dict_load = list_flextypes('Input_Data/flex_load_SHNetzHS_190517_sub'+str(i)+'.txt')
#         noDR_SOcosts, opt_SOcosts, alpha, beta = CAToU.get_benchmark(sub_dict_load,el_share,sto_share,penalty,max_load,max_sto,p_array)
#         df_thresholds = df_thresholds.append(pd.DataFrame(columns=['flex_file','noDR_SOcosts', 'opt_SOcosts', 'alpha', 'beta'],data=[['flex_load_SHNetzHS_190517_sub'+str(i)+'.txt',noDR_SOcosts, opt_SOcosts, alpha, beta]]))    
#     df_thresholds.to_csv('df_thresholds_'+flex_file.split('.')[0]+'.csv')
#     return sub_dict_load

def create_price_ts(df_prices,variance_vol,variance_for,AR,s_settings):
    price_WS = 0.0
    # actual price
    for ind in df_prices.index:
        df_prices['price_WS'].loc[ind] = df_prices['seasonal_add'].loc[ind] + price_WS
        price_WS = AR * price_WS + np.random.normal(scale=variance_vol*df_prices['seasonal_add'].loc[ind])
    # forecast
    add = np.random.normal(loc=0.0, scale=variance_for)
    df_prices['price_WS_for'] = 0.0
    for ind in df_prices.index:
        add = AR * add + np.random.normal(loc=0.0, scale=variance_for)
        df_prices['price_WS_for'].loc[ind] = df_prices['price_WS'].loc[ind] + add
    # normalize
    off_peak_price = df_prices.loc[df_prices['event_ToU'] == 0]['price_WS'].mean()
    df_prices['cost'] = df_prices['price_WS']*df_prices['seasonal_load']
    cost_off = df_prices.loc[df_prices['event_ToU'] == 0]['cost'].sum()
    energy_off = df_prices.loc[df_prices['event_ToU'] == 0]['seasonal_load'].sum()
    off_peak_price = cost_off/energy_off

    df_prices[['price_WS', 'price_WS_for']] = df_prices[['price_WS', 'price_WS_for']] / off_peak_price
    # event assignment
    df_prices['event'] = 0
    df_prices['event'].loc[df_prices['price_WS'] > s_settings['p_threshold']] = 1
    df_prices['event_for'] = 0
    df_prices['event_for'].loc[df_prices['price_WS_for'] > s_settings['p_threshold']] = 1
    # Add inflexible load
    df_prices['inel_load'] = 0.  # Can be replaced by real data
    df_prices['inel_load_for'] = 0.
    P_max_inflex_load = df_prices['inel_load'].max()
    P_max_flex_load = s_settings['P_max']
    inel_share = s_settings['inel_share']
    if P_max_inflex_load > 0.0:
        scale_inflex = inel_share / (1. - inel_share) * P_max_flex_load / P_max_inflex_load
    else:
        scale_inflex = 0.0
    df_prices['inel_load'] = scale_inflex * df_prices['inel_load']
    df_prices['inel_load_for'] = scale_inflex * df_prices['inel_load_for']
    # Add load threshold
    if s_settings['C_share'] == 999:
        df_prices['load_threshold'] = 999
    else:
        df_prices['load_threshold'] = (df_prices['inel_load'] + s_settings['P_max']).max() * s_settings['C_share']
    return df_prices

# Uses real-world data as a basis and noise for forecasts
def create_events_AR(s_settings,run,ind_code):
    ToU_start = 18
    ToU_end = 21
    AR_for = 0.5
    additive = False

    variance_vol = s_settings['volatility']
    variance_for = s_settings['forecast']
    convergence = s_settings['convergence'] # training time
    no_periods = s_settings['no_periods'] # test time

    # read in RW data
    path = 'Input_Data/'
    file = s_settings['price_file']  # _YYYYMM
    df_RW_data = pd.read_csv(path + file, index_col=[0], parse_dates=True)
    df_RW_data.sort_index(inplace=True)
    df_DAM_LMP = df_RW_data.loc[df_RW_data['LMP_TYPE'] == 'LMP']
    df_DAM_LMP['INTERVALSTARTTIME_PST'] = pd.to_datetime(df_DAM_LMP['INTERVALSTARTTIME_GMT']) - pd.Timedelta(hours=7)
    df_DAM_LMP.index = df_DAM_LMP['INTERVALSTARTTIME_PST']
    df_DAM_LMP.sort_index(inplace=True)

    # read in demand data
    # Get demand levels for weighting
    # Download from CAISO OASIS (00_fetch_data.py)
    year = df_DAM_LMP.index[0].year
    month = df_DAM_LMP.index[0].month
    file = 'SystemDemand_' + str(year) + str(month).zfill(2) + '.csv'  # _YYYYMM
    df_demand = pd.read_csv(path + file, index_col=[0], parse_dates=True)
    df_demand = df_demand.loc[df_demand['XML_DATA_ITEM'] == 'SYS_FCST_5MIN_MW']
    df_demand = df_demand.loc[df_demand['TAC_AREA_NAME'] == 'CA ISO-TAC']
    df_demand['INTERVALSTARTTIME_PST'] = pd.to_datetime(df_demand['INTERVALSTARTTIME_GMT']) - pd.Timedelta(hours=7)
    df_demand.index = df_demand['INTERVALSTARTTIME_PST']
    df_demand.sort_index(inplace=True)

    # stationarize model
    if additive:
        df_DAM_LMP['detrended_add'] = signal.detrend(df_DAM_LMP['MW'])
        result_add = seasonal_decompose(df_DAM_LMP['detrended_add'], model='additive')
        df_DAM_LMP['seasonal_add'] = result_add.seasonal
        df_DAM_LMP['residuals'] = df_DAM_LMP['detrended_add'] - df_DAM_LMP['seasonal_add']
    else:
        df_DAM_LMP['trend'] = df_DAM_LMP['MW'] - signal.detrend(df_DAM_LMP['MW'])
        df_DAM_LMP['detrended_mult'] = df_DAM_LMP['MW']/df_DAM_LMP['trend']
        result_mult = seasonal_decompose(df_DAM_LMP['detrended_mult'], model='multiplicative')
        df_DAM_LMP['seasonal_mult'] = result_mult.seasonal
        df_DAM_LMP['residuals_exp'] = df_DAM_LMP['detrended_mult']/df_DAM_LMP['seasonal_mult']
        df_DAM_LMP['residuals'] = np.log(df_DAM_LMP['residuals_exp'])

    # estimate model order
    sel = ar_select_order(df_DAM_LMP['residuals'], maxlag=12, seasonal=False, old_names=False)
    res = sel.model.fit()

    # estimtae model
    mod = ARIMA(df_DAM_LMP['residuals'], order=(int(res.params.index[-1].split('.L')[-1]), 0, 0))
    res = mod.fit()
    res.params['sigma2'] = variance_vol * res.params['sigma2']

    # Create new data
    # Training

    start_time = pd.Timestamp(2020 - 1, 12, 31, 0, 0)
    end_time = start_time + pd.Timedelta(hours=convergence + 48)
    df_prices = pd.DataFrame(columns=['time'],
                             data=pd.date_range(start_time, end_time,
                                                freq='H'))
    df_prices.index = range(-24,-24+len(df_prices))

    df_prices['event_ToU'] = 0
    for tou in range(ToU_start, ToU_end + 1):
        df_prices['event_ToU'].loc[df_prices.index % 24 == tou] = 1.0

    df_prices['residuals'] = res.simulate(len(df_prices)).values

    if additive:
        df_prices['seasonal_add'] = 0.0
        for t in range(24):
            df_prices['seasonal_add'].loc[df_prices['time'].dt.hour == t] = result_add.seasonal.loc[result_add.seasonal.index.hour == t].mean()
        df_prices['price_WS'] = df_prices['residuals'] + df_prices['seasonal_add'] + df_DAM_LMP['MW'].mean()
    else:
        df_prices['seasonal_mult'] = 0.0
        df_prices['residuals_sim_log'] = res.simulate(len(df_prices)).values
        df_prices['residuals_sim'] = np.exp(df_prices['residuals_sim_log'])
        for t in range(24):
            df_prices['seasonal_mult'].loc[df_prices['time'].dt.hour == t] = result_mult.seasonal.loc[result_mult.seasonal.index.hour == t].mean()
        df_prices['wseasonal_sim'] = df_prices['seasonal_mult'] * df_prices['residuals_sim']
        # print('Benchmark test black swan')
        df_prices['price_WS'] = df_prices['wseasonal_sim'] * df_DAM_LMP['MW'].mean()

    df_prices['seasonal_load'] = 0.0
    for t in range(24):
        df_prices['seasonal_load'].loc[df_prices['time'].dt.hour == t] = df_demand['MW'].loc[
            df_demand.index.hour == t].mean()

    # forecast
    add = np.random.normal(loc=0.0, scale=variance_for)
    df_prices['price_WS_for'] = 0.0
    for ind in df_prices.index:
        add = AR_for * add + np.random.normal(loc=0.0, scale=variance_for)
        df_prices['price_WS_for'].loc[ind] = df_prices['price_WS'].loc[ind] + add

    # normalize
    df_prices['cost'] = df_prices['price_WS'] * df_prices['seasonal_load']
    cost_off = df_prices.loc[df_prices['event_ToU'] == 0]['cost'].sum()
    energy_off = df_prices.loc[df_prices['event_ToU'] == 0]['seasonal_load'].sum()
    off_peak_price = cost_off / energy_off
    df_prices[['price_WS', 'price_WS_for']] = df_prices[['price_WS', 'price_WS_for']] / off_peak_price

    # event assignment
    df_prices['event'] = 0
    df_prices['event'].loc[df_prices['price_WS'] > s_settings['p_threshold']] = 1
    df_prices['event_for'] = 0
    df_prices['event_for'].loc[df_prices['price_WS_for'] > s_settings['p_threshold']] = 1

    # Add inflexible load
    P_max_flex_load = s_settings['P_max']
    inel_share = s_settings['inel_share']
    inel_var = s_settings['inel_var']

    # Base inel
    df_prices['inel_load'] = 0.  # Can be replaced by real data
    df_prices['inel_load_for'] = 0.
    P_max_inflex_load = df_prices['inel_load'].max()
    if P_max_inflex_load > 0.0:
        scale_inflex = inel_share / (1. - inel_share) * P_max_flex_load / P_max_inflex_load
    else:
        scale_inflex = 0.0
    df_prices['inel_load'] = scale_inflex * df_prices['inel_load']
    df_prices['inel_load_for'] = scale_inflex * df_prices['inel_load_for']

    # Noise inel
    df_prices['inel_load'] = np.random.normal(0, np.sqrt(inel_var*P_max_flex_load), size=len(df_prices))

    # Add load threshold
    if s_settings['C_share'] == 999:
        df_prices['load_threshold'] = 999
    else:
        df_prices['load_threshold'] = (df_prices['inel_load'] + s_settings['P_max']).max() * s_settings['C_share']

    df_prices.to_csv('Input_Data/' + run + '_' + ind_code + '_training.csv')

    # Test - only one test set for comparability

    start_time = pd.Timestamp(2020 - 1, 12, 31, 0, 0)
    end_time = start_time + pd.Timedelta(hours=no_periods + 48)
    df_prices = pd.DataFrame(columns=['time'],
                             data=pd.date_range(start_time, end_time,
                                                freq='H'))
    df_prices.index = range(-24, -24 + len(df_prices))

    df_prices['event_ToU'] = 0
    for tou in range(ToU_start, ToU_end + 1):
        df_prices['event_ToU'].loc[df_prices.index % 24 == tou] = 1.0

    df_prices['residuals'] = res.simulate(len(df_prices)).values

    if additive:
        df_prices['seasonal_add'] = 0.0
        for t in range(24):
            df_prices['seasonal_add'].loc[df_prices['time'].dt.hour == t] = result_add.seasonal.loc[
                result_add.seasonal.index.hour == t].mean()
        df_prices['price_WS'] = df_prices['residuals'] + df_prices['seasonal_add'] + df_DAM_LMP['MW'].mean()
    else:
        df_prices['seasonal_mult'] = 0.0
        df_prices['residuals_sim_log'] = res.simulate(len(df_prices)).values
        df_prices['residuals_sim'] = np.exp(df_prices['residuals_sim_log'])
        for t in range(24):
            df_prices['seasonal_mult'].loc[df_prices['time'].dt.hour == t] = result_mult.seasonal.loc[
                result_mult.seasonal.index.hour == t].mean()
        # import pdb; pdb.set_trace()
        df_prices['wseasonal_sim'] = df_prices['seasonal_mult'] * df_prices['residuals_sim']
        # print('Black swan test: Increase volatility of time series')
        df_prices['price_WS'] = df_prices['wseasonal_sim'] * df_DAM_LMP['MW'].mean()

    df_prices['seasonal_load'] = 0.0
    for t in range(24):
        df_prices['seasonal_load'].loc[df_prices['time'].dt.hour == t] = df_demand['MW'].loc[
            df_demand.index.hour == t].mean()

    # forecast
    add = np.random.normal(loc=0.0, scale=variance_for)
    df_prices['price_WS_for'] = 0.0
    for ind in df_prices.index:
        add = AR_for * add + np.random.normal(loc=0.0, scale=variance_for)
        df_prices['price_WS_for'].loc[ind] = df_prices['price_WS'].loc[ind] + add

    # normalize
    df_prices['cost'] = df_prices['price_WS'] * df_prices['seasonal_load']
    cost_off = df_prices.loc[df_prices['event_ToU'] == 0]['cost'].sum()
    energy_off = df_prices.loc[df_prices['event_ToU'] == 0]['seasonal_load'].sum()
    off_peak_price = cost_off / energy_off
    df_prices[['price_WS', 'price_WS_for']] = df_prices[['price_WS', 'price_WS_for']] / off_peak_price

    # event assignment
    df_prices['event'] = 0
    df_prices['event'].loc[df_prices['price_WS'] > s_settings['p_threshold']] = 1
    df_prices['event_for'] = 0
    df_prices['event_for'].loc[df_prices['price_WS_for'] > s_settings['p_threshold']] = 1

    # Add inflexible load
    df_prices['inel_load'] = 0.  # Can be replaced by real data
    df_prices['inel_load_for'] = 0.
    P_max_inflex_load = df_prices['inel_load'].max()
    P_max_flex_load = s_settings['P_max']
    inel_share = s_settings['inel_share']

    # Base inel
    if P_max_inflex_load > 0.0:
        scale_inflex = inel_share / (1. - inel_share) * P_max_flex_load / P_max_inflex_load
    else:
        scale_inflex = 0.0
    df_prices['inel_load'] = scale_inflex * df_prices['inel_load']
    df_prices['inel_load_for'] = scale_inflex * df_prices['inel_load_for']

    # Noise inel
    df_prices['inel_load'] = np.random.normal(0, np.sqrt(inel_var*P_max_flex_load), size=len(df_prices))

    # Add load threshold
    if s_settings['C_share'] == 999:
        df_prices['load_threshold'] = 999
    else:
        df_prices['load_threshold'] = (df_prices['inel_load'] + s_settings['P_max']).max() * s_settings['C_share']

    df_prices.to_csv('Input_Data/' + run + '_' + ind_code + '_test.csv')
    return


# Uses real-world data as a basis and noise for forecasts
def create_events_syn(s_settings,run,ind_code):
    year = 2020
    month = 8
    ToU_start = 17
    ToU_end = 20
    AR = 0.5
    variance_vol = s_settings['volatility']
    variance_for = s_settings['forecast']
    convergence = s_settings['convergence'] # training time
    no_periods = s_settings['no_periods'] # test time

    # read in RW data
    path = 'Input_Data/'
    file = 'GLENWOOD_6_N005_DAM_' + str(year) + str(month).zfill(2) + '_seasonal.csv'  # _YYYYMM
    df_RW_data = pd.read_csv(path + file, index_col=[0], parse_dates=True)
    df_RW_data.sort_index(inplace=True)

    # Create new data
    # Training

    start_time = pd.Timestamp(year - 1, 12, 31, 0, 0)
    end_time = start_time + pd.Timedelta(hours=convergence + 48)
    df_prices = pd.DataFrame(columns=['time'],
                             data=pd.date_range(start_time, end_time,
                                                freq='H'))
    df_prices.index = range(-24,-24+len(df_prices))
    df_prices['seasonal_add'] = 0.0
    df_prices['seasonal_load'] = 0.0
    for t in range(24):
        df_prices['seasonal_add'].loc[df_prices['time'].dt.hour == t] = df_RW_data['seasonal'].loc[df_RW_data.index.hour == t].mean()
        df_prices['seasonal_load'].loc[df_prices['time'].dt.hour == t] = df_RW_data['seasonal_load'].loc[df_RW_data.index.hour == t].mean()
    df_prices['price_WS'] = 0.0
    df_prices['event_ToU'] = 0
    for tou in range(ToU_start, ToU_end + 1):
        df_prices['event_ToU'].loc[df_prices.index % 24 == tou] = 1.0

    df_prices = create_price_ts(df_prices, variance_vol, variance_for, AR, s_settings)
    df_prices.to_csv('Input_Data/' + run + '_' + ind_code + '_training.csv')

    # Test - only one test set for comparability

    start_time = pd.Timestamp(year - 1, 12, 31, 0, 0)
    end_time = start_time + pd.Timedelta(hours=no_periods + 48)
    df_prices = pd.DataFrame(columns=['time'],
                             data=pd.date_range(start_time, end_time,
                                                freq='H'))
    df_prices.index = range(-24, -24 + len(df_prices))
    df_prices['seasonal_add'] = 0.0
    df_prices['seasonal_load'] = 0.0
    for t in range(24):
        df_prices['seasonal_add'].loc[df_prices['time'].dt.hour == t] = df_RW_data['seasonal'].loc[df_RW_data.index.hour == t].mean()
        df_prices['seasonal_load'].loc[df_prices['time'].dt.hour == t] = df_RW_data['seasonal_load'].loc[df_RW_data.index.hour == t].mean()
    df_prices['price_WS'] = 0.0
    df_prices['event_ToU'] = 0
    for tou in range(ToU_start, ToU_end + 1):
        df_prices['event_ToU'].loc[df_prices.index % 24 == tou] = 1.0

    df_prices = create_price_ts(df_prices, variance_vol, variance_for, AR, s_settings)
    df_prices.to_csv('Input_Data/' + run + '_' + ind_code + '_test.csv')
    return

# Uses real-world data as a basis and noise for forecasts
def create_events_RWD(s_settings,run,ind_code):
    off_peak_price = 37.96590092794845
    year = 2020
    month = 8
    ToU_start = 17
    ToU_end = 20
    AR = 0.5
    variance = s_settings['forecast']
    # read in RW data
    path = 'Input_Data/'
    file = 'GLENWOOD_6_N005_DAM_' + str(year) + str(month).zfill(2) + '.csv'  # _YYYYMM
    df_RW_data = pd.read_csv(path + file, index_col=[0], parse_dates=True)
    df_RW_data.sort_index(inplace=True)
    df_RW_data = df_RW_data.loc[df_RW_data['LMP_TYPE'] == 'LMP']
    # process data
    df = df_RW_data[['MW']]
    df_events = df.iloc[:24].copy() # Last day of previous year
    for m in range(1,13):
        if m == 2:
            df_events = df_events.append(df.iloc[:(29*24)])
        elif m in [1,3,5,7,8,10,12]:
            df_events = df_events.append(df)
        else:
            df_events = df_events.append(df.iloc[:(30 * 24)])
    df_events = df_events.append(df.iloc[:24]) # First day of following year
    df_events['time'] = pd.date_range(pd.Timestamp(2019,12,31),periods=len(df_events),freq='H')
    df_events.index = range(-24,len(df_events)-24)
    df_events.rename(columns={'MW':'price_WS'},inplace=True)
    df_events['event_ToU'] = 0
    for tou in range(ToU_start, ToU_end + 1):
        df_events['event_ToU'].loc[df_events.index % 24 == tou] = 1.0
    df_events_test = df_events.copy()

    # create training set
    df_events['price_WS_for'] = 0.0
    add = np.random.normal(loc=0.0, scale=variance)
    for ind in df_events.index:
        add = AR*add + np.random.normal(loc=0.0, scale=variance)
        df_events['price_WS_for'].loc[ind] = df_events['price_WS'].loc[ind] + add
    # normalize
    df_events[['price_WS','price_WS_for']] = df_events[['price_WS','price_WS_for']]/off_peak_price
    # event assignment
    df_events['event'] = 0
    df_events['event'].loc[df_events['price_WS'] > s_settings['p_threshold']] = 1
    df_events['event_for'] = 0
    df_events['event_for'].loc[df_events['price_WS_for'] > s_settings['p_threshold']] = 1
    # Add inflexible load
    df_events['inel_load'] = 0 # Can be replaced by real data
    df_events['inel_load_for'] = 0
    P_max_inflex_load = df_events['inel_load'].max()
    P_max_flex_load = s_settings['P_max']
    inel_share = s_settings['inel_share']
    if P_max_inflex_load > 0.0:
        scale_inflex = inel_share / (1. - inel_share) * P_max_flex_load / P_max_inflex_load
    else:
        scale_inflex = 0.0
    df_events['inel_load'] = scale_inflex * df_events['inel_load']
    df_events['inel_load_for'] = scale_inflex * df_events['inel_load_for']
    # Add load threshold
    if s_settings['C_share'] == 999:
        df_events['load_threshold'] = 999
    else:
        df_events['load_threshold'] = (df_events['inel_load'] + s_settings['P_max']).max() * s_settings['C_share']
    # Save
    df_events.to_csv('Input_Data/' + run + '_' + ind_code + '_training.csv')

    # Create test set
    # create training set
    df_events_test['price_WS_for'] = 0.0
    add = np.random.normal(loc=0.0, scale=variance)
    for ind in df_events_test.index:
        add = AR * add + np.random.normal(loc=0.0, scale=variance)
        df_events_test['price_WS_for'].loc[ind] = df_events_test['price_WS'].loc[ind] + add
    # normalize
    df_events_test[['price_WS', 'price_WS_for']] = df_events_test[['price_WS', 'price_WS_for']] / off_peak_price
    # event assignment
    df_events_test['event'] = 0
    df_events_test['event'].loc[df_events_test['price_WS'] > s_settings['p_threshold']] = 1
    df_events_test['event_for'] = 0
    df_events_test['event_for'].loc[df_events_test['price_WS_for'] > s_settings['p_threshold']] = 1
    # Add inflexible load
    df_events_test['inel_load'] = 0  # Can be replaced by real data
    df_events_test['inel_load_for'] = 0
    P_max_inflex_load = df_events_test['inel_load'].max()
    P_max_flex_load = s_settings['P_max']
    inel_share = s_settings['inel_share']
    if P_max_inflex_load > 0.0:
        scale_inflex = inel_share / (1. - inel_share) * P_max_flex_load / P_max_inflex_load
    else:
        scale_inflex = 0.0
    df_events_test['inel_load'] = scale_inflex * df_events_test['inel_load']
    df_events_test['inel_load_for'] = scale_inflex * df_events_test['inel_load_for']
    # Add load threshold
    if s_settings['C_share'] == 999:
        df_events_test['load_threshold'] = 999
    else:
        df_events_test['load_threshold'] = (df_events_test['inel_load'] + s_settings['P_max']).max() * s_settings['C_share']
    # Save
    df_events_test.to_csv('Input_Data/' + run + '_' + ind_code + '_test.csv')
    return

#estimate baseline Q NN
def get_baseline_Q(model):
    return model

def result_folder_path(run,flex_file):
    results = 'Results/'+run
    if not os.path.exists(results):
        os.makedirs(results)
    results += '/'+flex_file
    if not os.path.exists(results):
        os.makedirs(results)
    return results

def save_assumptions(dict_env,no,SO_data,SO_exp,period,T,flex_file,target_load,pen,p_array,lr,decay,epsilon_init,gamma=0.0,policy=None,alg=None):
    print(no)
    df_details = pd.DataFrame(index=range(15),columns=['Parameter','Value'])
    df_details.iloc[0] = ['SO_data', str(SO_data)]
    df_details.iloc[1] = ['SO_exp', SO_exp]
    df_details.iloc[2] = ['period' , period]
    df_details.iloc[3] = ['T' , T]
    df_details.iloc[4] = ['flex_file' , flex_file]
    df_details.iloc[5] = ['target_load' , target_load]
    df_details.iloc[6] = ['penalty' , pen]
    df_details.iloc[7] = ['p_array' , str(p_array)]
    df_details.iloc[8] = ['lr' , lr]
    df_details.iloc[9] = ['decay' , decay]
    df_details.iloc[10] = ['epsilon_init' , epsilon_init]
    df_details.iloc[11] = ['gamma' , gamma]
    df_details.iloc[12] = ['policy' , policy]
    df_details.iloc[13] = ['no' , no]
    df_details.iloc[14] = ['algorithm' , alg]
    df_details.to_csv(dict_env['folder_results']+'/'+no+'_details_'+alg+'.csv')
    df_details.set_index('Parameter',inplace=True)
    return df_details.to_dict()['Value']

def dict_to_csv(dict_name,csv,alg,Q_type):
    df_dict = pd.DataFrame(index=dict_name.keys())
    for key in dict_name.keys():
        i = 0
        try:
            for el in dict_name[key]:
                df_dict.at[key,i] = el
                i += 1
        except:
            df_dict.at[key,i] = dict_name[key]
    #rename index
    if Q_type == 'Q_all':
        if alg == 'SARSA_T':
            df_dict.index.names = ['hour','prev_ind','Congestion','price_ind','N']
        else:
            df_dict.index.names = ['hour','Congestion','price_ind','N']
    elif Q_type == 'Q':
        if alg == 'SARSA_T':
            df_dict.index.names = ['hour','prev_ind','Congestion']
        else:
            df_dict.index.names = ['hour','Congestion']
    print(df_dict)
    return df_dict.to_csv(csv)

#flattens any tuple to list
def flatten(q):
    q_list = []
    for i in q:
        if isinstance(i,int) or isinstance(i,float):
            q_list += [i]
        elif isinstance(i,tuple):
            for j in i:
                if isinstance(j,int) or isinstance(j,float):
                    q_list += [j]
                elif isinstance(j,tuple):
                    for k in j:
                        q_list += [k]
                else:
                    print(str(j)+' is not known 2')
        else:
            print(str(i)+' is not known 1')
    return q_list

def gen_df(Q,state_list=None,actions=None):
    list_Q = [q for q in Q.items()]
    #Initialize df
    if not state_list:
        state_list = ['state']*len(flatten(list_Q[0][0]))
    if not actions:
        if isinstance(list_Q[0][1],int) or isinstance(list_Q[0][1],float):
            actions = ['actions']
        else:
            actions = ['actions']*list_Q[0][1].shape[0]
    df_Q = pd.DataFrame(columns=state_list+actions)
    #Start filling in df
    for q in list_Q:
        state = flatten(q[0])
        if isinstance(q[1],int) or isinstance(q[1],float):
            next_row = state + [q[1]]
        else:
            next_row = state + list(q[1])
        try:
            df_Q = df_Q.append(pd.DataFrame(columns=df_Q.columns,data=[next_row]))
        except:
            print(df_Q)
            print(state_list + actions)
            print(next_row)
            sys.exit('Error in appending')
    return df_Q

def check_convergence(Q,prev_Q,converged):
    equal = True
    for k in Q.keys():
        if not np.argmax(Q[k]) == np.argmax(prev_Q[k]):
            equal = False
            break
    if equal:
        converged += 1
    else:
        converged = 0 #reset  
    return converged

def gen_foldername(sysop):
    namestring = 'T-%02d' % sysop.T
    namestring +=  '-F-%03d' % (sysop.p[1][0]*100)
    namestring += '.csv'
    return namestring

#Generates file name
def gen_filename(load, table, sysop, load_type, loads_sep=False):
    #Load
    namestring = 'L'+load.ID+load.exp
    if load.prob:
        namestring += '%03d' % int(round(load.prob*100,0))
    #Flex type
    namestring += '-'+load_type
    #SysOp
    if sysop.data:
        namestring += '-' + sysop.data + str(sysop.exp)[:3]
    else:
        namestring += '-None' + str(sysop.exp)[:3]
    if sysop.prob:
        namestring += str(sysop.prob*100)
    if loads_sep:
        sep = '_sep'
    else:
        sep = ''
    namestring += sep
    namestring += '.csv'
    return namestring

#Initializes probabilities for first run (for RL only)
#Copies congestion to a (always correct pick)
def init_probs(dict_env,sysop,load,runset,t):
    #Initialize actions (could also be correct/according to congestion)
    dict_env['df_data']['a'] = 0
    #Create probs
    df_data_rel = dict_env['df_data'].iloc[:sysop.T+1]
    
    #prob matrix : time x net_prices x net_prices
    res_prob = (1 - load.prob)/(sysop.p.shape[0] - 1) #simplest form: repeated price event gets prob, others share (1-p) equally
    probs = np.ones((runset.mpc,sysop.p.shape[0],sysop.p.shape[0]))*res_prob
    """res_prob depends on cong/no cong"""
    probs[:,0,0] = load.prob #for no congestion
    for p_ind in range(1,sysop.p.shape[0]): #for congestion
        for p_ind2 in range(1,sysop.p.shape[0]):
            probs[:,p_ind,p_ind2] = load.prob/(sysop.p.shape[0]-1) + res_prob*(sysop.p.shape[0] - 2)/(sysop.p.shape[0] - 1)
    
    #Signifies level of congestion/congestion pricing
    a_prev = int(df_data_rel['a'].iloc[0])
    #Set up current flex payments
    for ind in range(len(df_data_rel)-1):
        a_t = int(df_data_rel['a'].iloc[ind+1])
        probs[ind,:,:] = 0.0
        probs[ind,a_prev,a_t] = 1.0
        a_prev = a_t
    dict_env['probs'] = probs
    return dict_env

#For simulation / general_mpc only
def get_probs(df_data_rel,sysop,load,runset,t):
    #prob matrix is transition matrix: time x net_prices x net_prices
    if sysop.p.shape[0] > 1:
        res_prob = (1 - load.prob)/(sysop.p.shape[0] - 1) #simplest form: repeated price event gets prob, others share (1-p) equally
        probs = np.ones((runset.mpc,sysop.p.shape[0],sysop.p.shape[0]))*res_prob
    else:
        probs = np.ones((runset.mpc,sysop.p.shape[0],sysop.p.shape[0]))
        return probs
    #Default
    for p_ind in range(sysop.p.shape[0]):
        probs[:,p_ind,p_ind] = load.prob
    #Signifies level of congestion/congestion pricing
    cong_prev = int(df_data_rel['Congestion'].iloc[0])
    #Set up current flex payments
    for ind in range(len(df_data_rel)-1):
        cong_t = int(df_data_rel['Congestion'].iloc[ind+1])
        probs[ind,:,:] = 0.0
        probs[ind,cong_prev,cong_t] = 1.0
        cong_prev = cong_t
    return probs

def get_probs_RL(env,sysop,load,runset,t,a,df_cong):
    probs = env[0]['probs']
    a0 = int(df_cong['a'].loc[t]) #first / current action
    env[0]['df_congdata'].at[t+sysop.T,'a'] = a
    for tau in range(1,sysop.T+1):
        a_next = int(df_cong['a'].loc[t+tau])
        probs[tau-1,:,:] = 0.0
        probs[tau-1,a0,a_next] = 1.0
        a0 = a_next 
    return probs

#Rewrite prob vector based on new action (for RL only)
def get_probs_policy(probs,sysop,load,runset,t,a,dict_env):
    a0 = int(dict_env['df_data']['a'].loc[t]) #first / current action
    for tau in range(1,sysop.T+1):
        a_next = int(dict_env['df_data']['a'].loc[t+tau])
        probs[tau-1,:,:] = 0.0
        probs[tau-1,a0,a_next] = 1.0
        a0 = a_next 
    dict_env['probs'] = probs
    return dict_env

#Array of aggregated elastic load
#els: d_price, d_demand, df_load['Load'], [gross load per p in p_array] 
def get_els(list_el,df_data,sysop):
    els_tot = np.zeros([len(df_data),3+sysop.p.shape[0]])
    els = np.empty([len(df_data),3+sysop.p.shape[0]])
    for el in list_el:
        els[:,0] = el.d_price
        els[:,1] = el.d_demand
        df_interm = pd.DataFrame(index=el.df_profile.index[sysop.period:],data=el.df_profile['Load'].loc[sysop.period:])
        df_load = df_data.join(df_interm)
        #Include only load for which system data is available
        """Include into csv files themselves!!"""
        df_load['Load'] = df_load['Load']*100
        els[:,2] = df_load['Load']
        
        for i in range(sysop.p.shape[0]):
            #Lower net price -> Load increase
            diff_p = sysop.p[i] - sysop.p[0]
            tmp_array = np.empty([els.shape[0],2])
            tmp_array[:,0] = els[:,2]*(1-diff_p*el.d_price)
            if diff_p <= 0:
                tmp_array[:,1] = els[:,2]*(1+el.d_demand)
                els[:,3+i] = np.amin(tmp_array,axis=1)
            else:
                tmp_array[:,1] = els[:,2]*(1-el.d_demand)
                els[:,3+i] = np.amax(tmp_array,axis=1)
        els_tot += els
    
    els_tot[:,0] = np.nan
    els_tot[:,1] = np.nan
    return els_tot

def get_els_sep(list_el,df_data,sysop):
    #3D: el, t, p
    if sysop.data:
        len_df = len(df_data)
    else:
        len_df = len(list_el[0].df_profile)
    els_sep = np.zeros([len(list_el),len_df,sysop.p.shape[0]])
    for el in list_el:
        els = np.zeros([len_df,sysop.p.shape[0]])
        if sysop.data:
            temp_df = df_data.join(pd.DataFrame(index=el.df_profile.index,data=el.df_profile['Load']))
        else:
            temp_df= pd.DataFrame(index=el.df_profile.index,data=el.df_profile['Load'])
        els[:,0] = temp_df['Load']
        for i in range(1,sysop.p.shape[0]): #0th entry is p itself
            #linear change
            delta_p = (sysop.p[i][0] - sysop.p[0][0])/sysop.p[0][0]
            if abs(delta_p) <= el.d_price:
                factor = -delta_p/el.d_price*el.d_demand + 1
                els[:,i] = factor*els[:,0]
            else:
                els[:,i] = (1 - np.sign(sysop.p[i][0]-sysop.p[0][0]) * el.d_demand)*els[:,0]    
        els_sep[list_el.index(el),:,:] = els
    return els_sep

def get_optaction(els,df_sol_el,p,cong,t,t_rel):
    if cong == 0:
        L_base = els[t_rel,2]
        df_sol_el.at[t] = [L_base,0.0,0,L_base*p]
    else:
        p_ind = cong
        L_net = els[t_rel,3+p_ind]
        L_base = els[t_rel,2]
        df_sol_el.at[t] = [L_net,L_net-L_base,1,L_net*p]
    return df_sol_el

def get_optaction_RL(els,p,cong,t,t_rel):
    if cong == 0:
        L_base = els[t_rel,2]
        L_net = L_base
    else:
        p_ind = cong
        L_net = els[t_rel,3+p_ind]
        L_base = els[t_rel,2]
    return L_net,L_net-L_base

def get_alpha(N,day,alpha_init):
    if isinstance(alpha_init,str):
        if alpha_init == 'expday':
            alpha = 1/day
        elif 'expday' in alpha_init:
            fac = int(alpha_init[6:])
            alpha = 1/((day-1)/fac + 1)
        elif alpha_init == 'exp':
            alpha = 1/N
        elif ('exp' in alpha_init):
            fac = int(alpha_init[3:])
            alpha = 1/(1+(N-1)/fac)
        return alpha
    else:
        return alpha_init

def list_flextypes(flex_file):
    list_sto = []
    list_inter = []
    list_shift = []
    list_el = []
    
    file = open(flex_file, 'r') 
    for line in file: 
        flex_load = eval(line)
        if isinstance(flex_load,Storage):
            list_sto += [flex_load]
        elif isinstance(flex_load,Interruptible):
            list_inter += [flex_load]
        elif isinstance(flex_load,Shiftable):
            list_shift += [flex_load]
        elif isinstance(flex_load,Elastic):
            list_el += [flex_load]
        else:
            print(flex_load)
            print('No such flex type')
    
    list_lp = list_inter + list_shift
    dict_load = {'list_sto': list_sto, 'list_inter': list_inter, 'list_shift': list_shift, 'list_el': list_el, 'list_lp': list_lp}
    return dict_load

def initialize_el(dict_load, df_data, runset, loads_sep, el_factor, sysop):
    list_el = dict_load['list_el']
    h0 = int(df_data.index[0])
    if loads_sep:
        cols = [str(l.load_ID) + '_' + str(l.d_price)+'_'+str(l.d_demand) for l in list_el]
        df_sol_el = pd.DataFrame(index=range(h0, h0+len(df_data)-runset.mpc+1),columns=cols,data=0.0)  # Only saves realized states and decisions
    #All load responses together, important for RL
    else:
        df_sol_el = pd.DataFrame(index=range(h0, h0+len(df_data)-runset.mpc+1),columns=['L','u','x','min_costs'],data=0.0)  # Only saves realized states and decisions 
    if len(list_el) > 0:
        if loads_sep:
            els = get_els_sep(list_el,df_data,sysop)*el_factor
        else:
            els = get_els(list_el,df_data,sysop)*el_factor
    else:
        els = np.nan
    return list_el, df_sol_el, els
