# -*- coding: utf-8 -*-
"""
This module includes different modular RL design functions:
    - definition of R
    - definition of SO
    - normalization of R
    
"""
import pandas as pd
import numpy as np
import itertools

# Maximum capacity
max_C = 11.

#Reward normalization
min_R = 0.0

# Determines baseline compared to which rewards are normalized for stable learning
def determine_baseline(df_data_noDR_baseline):
    # Option 1: No baseline
    df_baseline = pd.DataFrame(index=list(itertools.product(range(24),[0,1])),columns=['Rewards'],data=0.0)
    # Option 2: Fixed price baseline
    df_baseline = df_data_noDR_baseline[['R_proc', 'R_cong', 'R_CS', 'Rewards']].loc[:24]
    return df_baseline

def get_forecasted_state(df_data,t): # forecasted state in t+T
    no_forward_periods = 0 #3 #0 # number of prev retail prices to include for full reward calculation and state update
    no_forward_WSperiods = 0  # 3 #0 # number of prev WS prices to include for full reward calculation and state update
    state_cols = ['sin','cos','price_WS_for_t'] # for saving opt policies later on

    # Pack state
    np_state_for = np.array((np.sin(t*2*np.pi/24),np.cos(t*2*np.pi/24)))
    for dt in range(no_forward_periods):
        np_price = np.array((df_data['Price_f'].loc[t - no_forward_periods + dt]))
        np_state_for = np.hstack((np_state_for,np_price))
    for dt in range(no_forward_WSperiods):
        np_price = np.array((df_data['price_WS_for'].loc[t - no_forward_WSperiods + dt]))
        np_state_for = np.hstack((np_state_for,np_price))
    norm_WS_price = pt_to_pf(df_data['price_WS_for'].loc[t])
    np_cong_for = np.array((norm_WS_price))  # that's relevant for policy choice
    np_state_for = np.hstack((np_state_for,np_cong_for)).reshape(1, len(state_cols))
    return np_state_for, no_forward_periods, state_cols

# Creates matrix of all possible states for testing and evaluation purposes
def create_sbatch(state_dim,p_threshold,max_price):
    import itertools
    norm_p_threshold = pt_to_pf(p_threshold)
    norm_max_price = 1.0
    # [[-1, 1]] * (state_dim - 2 - 1) : combination of prev WS and retail prices
    # - 2 (for time) - 1 (for WS price in t)
    cong_comb = [[-1, 0.0]] * (state_dim - 2 - 1) + [[norm_p_threshold, (norm_p_threshold + norm_max_price) / 2., norm_max_price]]
    all_cong_comb = list(itertools.product(*cong_comb))
    s_batch = np.ones((len(all_cong_comb)*24,state_dim)) #For batch forecasting
    i = 0
    for t in range(24):
        for cong in all_cong_comb: # FOR TIME STATE ONLY
            s_batch[i,:] = [np.sin(t*2*np.pi/24),np.cos(t*2*np.pi/24)] +list(cong)
            i += 1
    return s_batch

# Normalize R (baselining + scaling + inverting)
def normalize_R(R_t,df_baseline,t,cong_t):
    # should be either common mu for all t (and then divide by common std)
    # OR only subtract t-specific mean (and don't divide)
    R_base_mu = df_baseline['Rewards'].mean() #loc[t%24]
    R_base_std = df_baseline['Rewards'].std()
    if R_base_std != 0.0:
        R_norm = (R_t - R_base_mu) / R_base_std
    else:
        R_norm = R_t
    return R_norm

# For normalization
def get_R_max(df_data):
    R_max = df_data['SO_costs'].max()*2
    return R_max

# Normalize value function Q
def normalize_Q(Q_t, max_Q):
    Q_norm = Q_t/max_Q + 1.0
    Q_norm = min(max(Q_norm,0.0),1.0)
    return Q_norm

# De-normalize value function Q
def denormalize_Q(Q_norm, max_Q):
    Q = (Q_norm - 1.)*max_Q
    return Q

def determine_price(df_data,sysop,t,actor):
    s_T_for = get_forecasted_state(df_data, t)
    p_T_f = actor.model.predict(s_T_for)[0][0]
    p_T = pf_to_pt(p_T_f)
    p_T = round(p_T, 3)
    return p_T, p_T_f

# Determines the load target under congestion for different reduction policies
def determine_loadthreshold(df_load,congestion_type,DR_sett,DR_amount):
    if DR_sett == 'fixedred': # baseline should be reduced by a fixed amount
        if congestion_type == 'L':
            df_load['load_threshold'] = df_load['agg_load'] - DR_amount
            load_threshold = df_load['load_threshold'].to_list()
        elif congestion_type == 'G':
            df_load['load_threshold'] = df_load['agg_load'] + DR_amount
            load_threshold = df_load['load_threshold'].to_list()
    elif DR_sett == 'relred': # baseline should be reduced by a fixed percentage
        assert DR_amount <= 1.0
        assert DR_amount >= 0.0
        if congestion_type == 'L':
            df_load['load_threshold'] = df_load['agg_load']*(1. - DR_amount)
            load_threshold = df_load['load_threshold'].to_list()
        elif congestion_type == 'G':
            df_load['load_threshold'] = df_load['agg_load']*(1. - DR_amount)
            load_threshold = df_load['load_threshold'].to_list()
    elif DR_sett == 'fixedthreshold': # baseline should be reduced to a fixed load threshold
        load_threshold = [DR_amount]*len(df_load) #constant load threshold: for 'L': maximum load; for 'G': minimum load
    else:
        import sys; sys.exit('This DR_sett is not defined')
    return load_threshold

# Definition of rewards for training
def determine_reward(sysop,t,df_data,df_data_noDR,penalty,penalty_0,p_t,is_noDR=False):
    regularizer = p_t
    # Reward as sum of procurement cost, congestion penalty, regularization, and customer surplus
    R_proc = df_data['agg_load'].loc[t]*df_data['price_WS'].loc[t]
    df_data.at[t, 'R_proc'] = R_proc
    R_cong = max(df_data['agg_load'].loc[t] - df_data['load_threshold'].loc[t],0)*penalty
    df_data.at[t, 'R_cong'] = R_cong
    if is_noDR:
        R_CS = 0.0
    else:
        L_t_baseline = df_data_noDR['agg_load'].loc[t % 24 + 24] - df_data_noDR['inel_load'].loc[t % 24 + 24]
        baseline_price = df_data_noDR['Price'].mean()
        R_CS = (df_data['Price'].loc[t] + baseline_price) / 2. * (L_t_baseline - (df_data['agg_load'].loc[t] - df_data['inel_load'].loc[t]))
    df_data.at[t, 'R_CS'] = R_CS
    R = - (R_proc + R_cong + R_CS)
    df_data.at[t, 'Rewards'] = R
    R_alt = R
    return df_data, R, R_alt
                
# Definition of SO costs for evaluation of program performance
# 21/02/17 : SO is now defined like R in get_R_givenpolicy(), i.e. R = SO in cong=1 but SO = 0.0
def determine_so(sysop,t,df_data,df_load,penalty,p_t):
    load_threshold_t = df_load['load_threshold'].loc[t]
    cong_act_t = df_data['event'].loc[t]
    agg_load = df_data['agg_load'].loc[t]
    if sysop.DRtype == 'L':
        # Wholesale market scenario
        if load_threshold_t >= 999:
            pass
        # Congestion scenario
        else:
            regularizer = p_t
            if cong_act_t == 1:
                SO = max(agg_load - load_threshold_t,0)*penalty + max(load_threshold_t - agg_load,0)*regularizer
            else:
                SO = max(agg_load - max_C, 0) * penalty
    elif sysop.DRtype == 'G':
        import sys;
        sys.exit('Not defined')
    df_data.at[t, 'SO_costs'] = SO
    return df_data, df_load, SO

min_price = 1.0
max_price = 5.0
congestion_type = 'L'

#Calculate absolute price vector from featurized one
def pf_to_pt(p_T_f):
    if congestion_type == 'L':
        p_T = np.round((p_T_f + 1.)/2.*(max_price - min_price) + min_price, 4)
    elif congestion_type == 'G':
        import sys; sys.exit('no such calculate_p() for G')
    return p_T

#Calculate featurized price vector from absolute one
def pt_to_pf(p_T):
    if congestion_type == 'L':
        p_T_f = np.round(2.*(p_T - min_price)/(max_price - min_price) - 1., 4)
    elif congestion_type == 'G':
        import sys; sys.exit('no such calculate_p() for G')
    return p_T_f
