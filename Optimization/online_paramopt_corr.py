# -*- coding: utf-8 -*-
"""
Created on Sun Jun 23 15:41:31 2019

@author: MLA

based on https://github.com/yanpanlau/DDPG-Keras-Torcs

Trains SARSA DDPG model on Q
"""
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
import statsmodels.api as sm
import cvxpy as cp
from tqdm import tqdm

import RL_design
import process_design
import benchmarking
pd.options.mode.chained_assignment = None

# Global parameters
M = 100000
prec = 3
prec_prices = 1
PRETRAINING = False

# Estimate demand functions
def estimate_demand_fct(df_exploration):
    # Include price lags
    df_exploration['Price_t-1'] = df_exploration['Price'].shift(1)
    df_exploration['Price_t-2'] = df_exploration['Price'].shift(2)
    df_exploration['Price_t-3'] = df_exploration['Price'].shift(3)
    df_exploration['Price_t-4'] = df_exploration['Price'].shift(4)
    df_exploration['Price_t+1'] = df_exploration['Price'].shift(-1)
    df_exploration['Price_t+2'] = df_exploration['Price'].shift(-2)
    df_exploration['Price_t+3'] = df_exploration['Price'].shift(-3)
    df_exploration['Price_t+4'] = df_exploration['Price'].shift(-4)
    df_exploration['Price_t+5'] = df_exploration['Price'].shift(-5)
    df_exploration['Price_t+6'] = df_exploration['Price'].shift(-6)

    # Include hour of the day
    df_exploration['time'] = pd.to_datetime(df_exploration['time'])
    df_exploration['hour'] = df_exploration['time'].dt.hour
    df_exploration['hour'] = df_exploration['hour'].astype(int)

    # Drop NaNs
    df_exploration = df_exploration.dropna(subset=['Price_t+6'])

    # Include constant
    df_exploration['const'] = 1

    # Estimate Parameters
    df_R = pd.DataFrame(index=range(24), columns=['a', 'b0', 'b1', 'b2', 'b3', 'b4'])
    for hour in (range(24)):
        df_exploration_h = df_exploration.loc[df_exploration['hour'] == hour]
        Y = df_exploration_h['agg_load']
        X = df_exploration_h[['const', 'Price', 'Price_t+1', 'Price_t+2', 'Price_t+3', 'Price_t+4']]
        # Estimate
        mod = sm.OLS(Y, X)
        res = mod.fit()
        # Save parameters
        df_R['a'].loc[hour] = res.params['const']
        df_R['b0'].loc[hour] = res.params['Price'] # defined as negative by regression
        df_R['b1'].loc[hour] = res.params['Price_t+1']
        df_R['b2'].loc[hour] = res.params['Price_t+2']
        df_R['b3'].loc[hour] = res.params['Price_t+3']
        df_R['b4'].loc[hour] = res.params['Price_t+4']

    # Assemble parameters
    df_parameters = df_R.transpose()
    for col in df_parameters.columns:
        df_parameters.rename(columns={col: 'h' + str(col)}, inplace=True)
    print('Minimum parameter: ', df_parameters.min().min())
    return df_parameters

# Package: constant
def get_constant(T,t,df_parameters,df_ts,df_noDR,p_b):
    # h = t%24 # hour of the day
    const = 0.
    for i in range(T):
        h = (t+i)%24 # this got corrected
        const += (-df_parameters['h'+str(h)].loc['a']*df_ts['price_WS'].loc[t+i] - p_b*(df_noDR['agg_load'].loc[(t+i)%24] - df_parameters['h'+str(h)].loc['a'])/2)
    return const

# Package: linear
def get_linear(T,t,df_parameters,df_ts,df_noDR,p_b):
    # import pdb; pdb.set_trace()
    h = t%24 # hour of the day
    max_lag = int(df_parameters.index[-1][1:])
    lin_params = np.zeros((T,1))
    # Get t: 0th element of B vector
    lin_0 = 0.0
    lin_0 -= df_ts['price_WS'].loc[t]*df_parameters['h'+str(h)].loc['b0'] # check coefficient
    lin_0 -= (df_noDR['agg_load'].loc[t%24] - df_parameters['h'+str(h)].loc['a'])/2
    lin_0 += p_b*df_parameters['h'+str(h)].loc['b0']/2 # check coefficient
    lin_params[[0]] = lin_0
    # Get tau > t: 1st etc element of B vector
    for tau in range(t+1,t+T):
        h = tau%24 # corrected
        j = tau - t
        lin = 0.0
        lin += (df_parameters['h'+str(h)].loc['a'] - df_noDR['agg_load'].loc[tau%24])/2
        for i in range(0,min(4+1,tau-t+1)): # four time lags
            h = (tau - i)%24
            lin += (p_b/2 - df_ts['price_WS'].loc[tau-i])*df_parameters['h'+str(h)].loc['b'+str(i)]
        # Save
        lin_params[[tau-t]] = lin
    return lin_params

# Package: quadratic
def get_quadratic(T,t,df_parameters):
    max_lag = int(df_parameters.index[-1][1:])
    qu_params = np.zeros((T,T))
    for i in range(T):
        for j in range(T):
            if (j-i) <= max_lag:
                h = (t+i)%24 # always the minimum
                if i == j:
                    qu_params[i,j] = df_parameters['h'+str(h)].loc['b0']/2 # crrected sign
                elif j > i: # upper triangle
                    qu_params[i,j] = df_parameters['h'+str(h)].loc['b'+str(j-i)]/4
                    qu_params[j,i] = df_parameters['h'+str(h)].loc['b'+str(j-i)]/4
    return qu_params

# Sample prices from grid
def sample_from_grid(df_data_sample,min_price,max_price):
    no_events = len(df_data_sample['Price'].loc[df_data_sample['event_for'] == 1])
    df_data_sample['Price'].loc[df_data_sample['event_for'] == 1] = np.random.uniform(min_price, max_price,
                                                                                      size=no_events)
    return df_data_sample

# Optimize prices based on given parametric demand function: fills in 'Price' column in df_data
def optimize_prices(df_data,df_data_noDR,demand_fct,sysop,no_periods):
    # INdicator whether optimization worked
    df_data['is_DCP'] = 1
    # Get no DR price
    p_b = 1.0
    p_noDR = df_data_noDR['Price'].mean()
    # Start optimization of prices (independent of the load dispatch)
    for t in tqdm(range(no_periods)):
        if df_data['event_for'].loc[t + sysop.T] == 1.0:
            # Variable
            varp = cp.Variable(24)
            # Package fct
            A = get_quadratic(24,t,demand_fct)
            B = get_linear(24,t,demand_fct,df_data,df_data_noDR,p_noDR)
            C = get_constant(24,t,demand_fct,df_data,df_data_noDR,p_noDR)
            # Constraints
            U = np.identity(24)
            U_vec_max = np.ones((24,)) * sysop.max_price
            U_vec_min = np.ones((24,)) * sysop.min_price
            # Prices which were already decided
            for tau in range(sysop.T):
                p_DR = df_data['Price'].loc[t + tau]
                U_vec_max[tau] = p_DR
                U_vec_min[tau] = p_DR
            # prices at non-event times
            for tau in range(24):
                if df_data['event_for'].loc[t + tau] == 0:
                    U_vec_max[tau] = p_b
                    U_vec_min[tau] = p_b
                elif tau >= 20: # end of optimization period, as we cut off optimization after 24
                    U_vec_max[tau] = p_b
                    U_vec_min[tau] = p_b
            try:
                # Solve
                prob = cp.Problem(cp.Maximize(C + varp.T @ A @ varp + B.T @ varp),  # cp.quad_form(p, A)
                                  [U @ varp <= U_vec_max,
                                   U @ varp >= U_vec_min])
                # Solve
                prob.solve()
                # Assign
                try:
                    p_T = np.round(varp.value[sysop.T],3)
                    if p_T >= 1.0:
                        df_data['Price'].loc[t + sysop.T] = p_T
                    else: # testing for rounding errors
                        import pdb;
                        pdb.set_trace()
                except:
                    import pdb; pdb.set_trace()
            except:
                # If optimization fails, set price to no DR price (which is higher than 1.0)
                df_data['Price'].loc[t + sysop.T] = p_noDR
                df_data['is_DCP'].loc[t + sysop.T] = 0
        else:
            df_data['Price'].loc[t + sysop.T] = p_b

    return df_data
   
#Run RL: SARSA for single period (Monte Carlo)
def linear_opt(results,settings,run,scenario,ind):    #1 means Train, 0 means simply Run
    print('Start parametric optimization')
    t0 = time.time()
    input_path = '' #'/Users/mlarlt/Documents/LMU_Cluster/'

    # Label for file saving
    ind_code = "{:02d}".format(int(scenario))+'_'+"{:04d}".format(int(ind))

    """Unpack settings"""

    runset = RunSet(mpc=24, folder=results, use_olddir=True, rpl_files=True)
    penalty = settings['penalty']  # penalty if exceeding threshold
    penalty_0 = settings['penalty_0']
    no_periods = int(settings['no_periods'])

    #Load characteristics
    dict_load = tools.list_flextypes('Input_Data/'+settings['flex_file'])
    load = Load(ID=settings['Load_ID'], exp=settings['exp'], prob=settings['Load_prob']) #'00' flexibly adapts a zero load profile to SysOp data
    
    #System characteristics
    inel_share = settings['inel_share']
    congestion_type = 'L' # load reduction only
    C_share = settings['C_share'] # if C_share = 999, wholesale market scenario/no congestion

    # Characteristics of DR policy
    min_price = 1.0
    max_price = settings['max_price']  # max DR price

    df_data_max = pd.read_csv(input_path + 'Input_Data/' + run + '_' + ind_code + '_test.csv', index_col=[0])
    max_price = df_data_max['price_WS_for'].max()

    sysop = SysOp(data=None, p=np.ones((1, 0)), T=int(settings['T']), exp=settings['SO_exp'], period=24,
                  DRtype='L', min_price=min_price, max_price=max_price) # hard-coded L for load reduction
    prob_for = settings['prob_correctevent'] #forecasting quality

    """Benchmarking: scenario without DR"""

    print('Run no DR to get alpha, beta etc.')
    if True:
        # Run no DR scenario
        df_data = pd.read_csv(input_path + 'Input_Data/' + run + '_' + ind_code + '_test.csv', index_col=[0])
        # df_data = pd.read_csv('Input_Data/00_' + ind_code + '_test.csv', index_col=[0])
        df_data['event_for'] = 0  # No price changes allowed
        df_data['Price'] = 1.
        df_data['Price_f'] = -1.0
        sysop.T = 24  # Use maximum time horizon to speed up simulation (under no DR, prices are fixed ahead)
        av_R_noDR, alpha, beta, gamma, delta, df_data_irrel, df_load = benchmarking.get_R_givenpolicy(df_data, df_data,
                                                                                                      runset, sysop,
                                                                                                      prob_for, None, load,
                                                                                                      dict_load,
                                                                                                      congestion_type,
                                                                                                      penalty, penalty_0,
                                                                                                      settings, alpha=None,
                                                                                                      beta=None, gamma=None,
                                                                                                      delta=None,
                                                                                                      no_periods=no_periods)
        # Save df_data with congestion time series to compare policies during training
        df_data.to_csv(results + '/' + ind_code + '_df_data_tmp.csv')

        #For future runs
        df_data_save = df_data.dropna(axis=0,inplace=False)
        df_data_save = df_data_save.loc[0:no_periods-1]
        df_data_save = df_data_save.merge(df_load,left_index=True,right_index=True)
        df_data_save.to_csv(results+'/'+ind_code+'_df_data_noDR_paramopt_corr.csv') #Needs to be separate to reuse for
    else:
        df_data = pd.read_csv(results + '/' + ind_code + '_df_data_tmp.csv',index_col=[0])
        df_data_save = pd.read_csv(results + '/' + ind_code + '_df_data_noDR_paramopt_corr.csv', index_col=[0])

    """Baseline for WS calculation"""

    sysop.T = int(settings['T'])

    """Estimate linear demand model - Using RL exploration data"""

    print('Estimate demand function')

    # Read test data for estimation
    label = 'DRL' # Based on which sampling data: 'DRL
    sub_i = 2160 # size of sampling data
    if label == 'DRL':
        df_data_RL = pd.read_csv(results + '/' + ind_code + '_df_data_RL.csv', index_col=[0])
        df_data_sample = df_data_RL.loc[:(sub_i)]
    elif label == 'rnd':
        print('Sample data')
        df_data_sample = pd.read_csv(input_path + 'Input_Data/' + run + '_' + ind_code + '_training.csv',
                              index_col=[0])
        df_data_sample['Rewards'] = 0.0
        df_data_sample['Price'] = 1.0
        df_data_sample = sample_from_grid(df_data_sample,min_price,max_price)
        df_data_sample['Price_f'] = -1.0
        _, _, _, _, _, df_data_sample, df_load_sample = benchmarking.get_R_optparampolicy(df_data_sample,df_data_save,runset,sysop,prob_for,load,dict_load,congestion_type,penalty,penalty_0,settings,alpha,beta,gamma=gamma,delta=delta,no_periods=sub_i)
        df_data_sample = df_data_sample.loc[~df_data_sample['agg_load'].isna()]
        df_data_sample.to_csv(results + '/' + ind_code + '_df_data_rnd_'+str(sub_i)+'_corr.csv')
    else:
        import sys; sys.exit('No such sampling label')
    # Estimate demand fct
    demand_fct = estimate_demand_fct(df_data_sample)
    demand_fct.to_csv(results + '/' + ind_code + '_demand_fct_' + label + '_'+str(sub_i)+'_corr.csv')
    
    """ Evaluate optimal variable price policy - Using test data"""

    df_data = pd.read_csv(input_path + 'Input_Data/'+run+'_'+ind_code+'_test.csv',index_col=[0])
    df_data['Rewards'] = 0.0 #reset
    df_data['Price'] = 1.0  # reset
    df_data['Price_f'] = -1.0

    # Optimize prices

    print('Optimize prices')
    df_data = optimize_prices(df_data,df_data_save,demand_fct,sysop,no_periods)

    # Apply optimal variable price policy

    print('Apply prices')
    av_R_optparam, alpha, beta, c, d, df_data, df_load = benchmarking.get_R_optparampolicy(df_data,df_data_save,runset,sysop,prob_for,load,dict_load,congestion_type,penalty,penalty_0,settings,alpha,beta,gamma=gamma,delta=delta,no_periods=no_periods)

    # Save
    df_data = df_data.loc[:no_periods-1]
    df_data = df_data.merge(df_load,left_index=True,right_index=True)
    df_data.to_csv(results+'/'+ind_code+'_df_data_optpolicy_paramopt_'+label+'_'+str(sub_i)+'_corr2.csv')
    
    delta_t = time.time() - t0 # Time needed for learning + evaluation of variable price policy

    """ Summarize results """
    
    res_list = [alpha,beta,gamma,delta,delta_t/60]
    res_list += [av_R_optparam,'Only sample data until '+str(sub_i) + ', '+label]
    try:
        df_results = pd.read_csv(results+'/df_results_paramopt_corr.csv',index_col=[0])
    except:    
        col_list = ['alpha','beta','gamma','delta','time[min]','av_R_optparam','Comment params']
        df_results = pd.DataFrame(columns=['id']+settings.index.tolist()+col_list)    
    df_results = df_results.append(pd.DataFrame(columns=df_results.columns,data=[[ind_code]+settings.tolist()+res_list]), ignore_index=True)
    df_results.to_csv(results+'/df_results_paramopt_corr.csv')
    return