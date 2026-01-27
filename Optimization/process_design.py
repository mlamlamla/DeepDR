# -*- coding: utf-8 -*-
"""
Defines probability matrices for price transition
"""
import numpy as np
from statistics import median

# ToU period
ToU = True
ToU_start = 15
ToU_end = 18
forecast_quality = [(1.0 - j*0.01) for j in range(25)]

# Congestion only depends on congestion in the previous period
def generate_cong_rnd(df_data,sysop,t,prob_for):
    if df_data['Congestion'].loc[t+sysop.T] == 0.0:
        cong_T1 = np.random.choice([0,1],p=[sysop.prob00,1-sysop.prob00])
    elif df_data['Congestion'].loc[t+sysop.T] == 1.0:
        cong_T1 = np.random.choice([0,1],p=[1-sysop.prob11,sysop.prob11])
    df_data.at[t+sysop.T+1,'Congestion'] = cong_T1
    df_data.at[t+sysop.T+1,'Congestion_for'] = np.random.choice([cong_T1,1-cong_T1],p=[prob_for,1.-prob_for])
    return df_data

# Congestion is correlated with ToU period
def generate_cong_ToU(df_data,sysop,t,prob_for):
    # If hour in ToU period
    if ((t+sysop.T+1)%24 >= ToU_start) & ((t+sysop.T+1)%24 <= ToU_end):
        cong_T1 = np.random.choice([0,1],p=[1.-sysop.prob11,sysop.prob11])
    else:
        cong_T1 = np.random.choice([0,1],p=[sysop.prob00,1.-sysop.prob00])
    df_data.at[t+sysop.T+1,'Congestion'] = cong_T1
    df_data.at[t+sysop.T+1,'Congestion_for'] = np.random.choice([cong_T1,1-cong_T1],p=[prob_for,1.-prob_for])
    df_data['Congestion_ToU'] = 0.0
    for tou in range(ToU_start, ToU_end + 1):
        df_data['Congestion_ToU'].loc[df_data.index % 24 == tou] = 1.0
    return df_data

#Rewrite prob vector based on new prices
#Sort and index for each time step
#Include only 1.0 and median price into distributino
def get_probs_policy(df_data,probs,sysop,load,runset,t,dict_env):
    #Prices in time
    price_vec = df_data['Price'].loc[t:t+sysop.T].to_list()
    # Possible prices
    price_temp = np.unique(df_data['Price'].loc[t:t + sysop.T])
    price_array = price_temp.reshape(price_temp.shape[0], 1)
    if not 1.0 in price_array:
        price_array = np.vstack((np.ones((1, 1)), price_array))
    else:
        # Check that 1.0 is at first position of the price vector
        if price_array[0][0] == 1.0:
            pass
        elif price_array[-1][0] == 1.0:
            price_array = np.vstack((np.ones((1, 1)), price_array[:-1, :]))
        else:
            import pdb;
            pdb.set_trace()
    if price_array.shape[0] == 1:  # if only base price
        price_med = 1.3  # hard-coded
        price_array = np.vstack((price_array, np.ones((1, 1)) * price_med))
    assert price_array[0][0] == 1.0, print('First price is not baseprice')
    sysop.p = price_array
    #Recreate probs
    if sysop.p.shape[0] > 1:
        probs = np.zeros((runset.mpc,sysop.p.shape[0],sysop.p.shape[0]))
        p_ind_0 = np.argwhere(price_vec[0] == price_array)[0][0]
        for tau in range(1,sysop.T+1):
            try:
                p_ind_next = np.argwhere(price_vec[tau] == price_array)[0][0]
            except:
                print('')
            probs[tau-1,p_ind_0,p_ind_next] = 1.0
            p_ind_0 = p_ind_next 
        #Always index 0 and the medium p_cong OR the last p_cong if applicable
        if p_ind_0 == 0:
            if price_array.shape[0]%2 == 0:
                price_med = median(price_array[1:])
            else:
                price_med = median(price_array)
            p_ind_med = np.argwhere(price_med[0] == price_array)[0][0]
        else:
            p_ind_med = 0
        # Transition from known to unknown
        if sysop.T < runset.mpc:
            tau = sysop.T+1
            probs[tau - 1, p_ind_0, p_ind_0] = load.prob
            #probs[tau - 1, p_ind_med, p_ind_med] = load.prob
            probs[tau - 1, p_ind_0, p_ind_med] = 1 - load.prob
            #probs[tau - 1, p_ind_med, p_ind_0] = 1 - load.prob
        # Unknown
        for tau in range(sysop.T+2,runset.mpc+1):
            probs[tau-1,p_ind_0,p_ind_0] = load.prob
            probs[tau-1,p_ind_med,p_ind_med] = load.prob
            probs[tau-1,p_ind_0,p_ind_med] = 1-load.prob
            probs[tau-1,p_ind_med,p_ind_0] = 1-load.prob
    else:
        probs = np.ones((runset.mpc,1,1))
    dict_env['probs'] = probs
    return dict_env, sysop

# For perfect load operator expectations
def get_probs_policy_perfect(df_data,probs,sysop,load,runset,t,dict_env):
    #Prices in time
    price_vec = df_data['Price'].loc[t:t+sysop.T].to_list()
    # Congestion in time
    cong_act_vec = df_data['event_for'].loc[(t):(t + runset.mpc)].to_list()
    #Possible prices
    price_temp = np.unique(df_data['Price'].loc[(t+sysop.T-24):(t+sysop.T)])
    price_array = price_temp.reshape(price_temp.shape[0],1)
    if not 1.0 in price_array:
        price_array = np.vstack((np.ones((1,1)),price_array))
    else:
        #Check that 1.0 is at first position of the price vector
        if price_array[0][0] == 1.0:
            pass
        elif price_array[-1][0] == 1.0:
            price_array = np.vstack((np.ones((1,1)),price_array[:-1,:]))
        else:
            import pdb; pdb.set_trace()
    if price_array.shape[0] == 1: # if only base price
        price_med = 1.3 # hard-coded
        price_array = np.vstack((price_array,np.ones((1,1))*price_med))
    assert price_array[0][0] == 1.0, print('First price is not baseprice')
    sysop.p = price_array
    #Recreate probs
    probs = np.zeros((runset.mpc,sysop.p.shape[0],sysop.p.shape[0]))
    p_ind_0 = np.argwhere(price_vec[0] == price_array)[0][0]
    # Notification period : prices are known
    for tau in range(1,sysop.T+1):
        try:
            p_ind_next = np.argwhere(price_vec[tau] == price_array)[0][0]
        except:
            import pdb; pdb.set_trace()
        probs[tau-1,p_ind_0,p_ind_next] = 1.0
        p_ind_0 = p_ind_next
    # Always index 0 and the medium p_cong OR the last p_cong if applicable
    p_ind_base = 0
    # Find median price to reduce complexity of optimization
    if price_array.shape[0]%2 == 0:
        price_med = median(price_array[1:])
    else:
        price_med = median(price_array)
    p_ind_med = np.argwhere(price_med[0] == price_array)[0][0]
    assert p_ind_base != p_ind_med, print('base and medium price are identical')
    # Price forecast past notification horizon
    if sysop.T < runset.mpc:
        # First split
        tau = sysop.T+1
        cong_T1 = cong_act_vec[tau]
        if cong_T1 == 0.0:
            probs[sysop.T, p_ind_0, p_ind_base] = load.prob #*forecast_quality[tau]
            probs[sysop.T, p_ind_0, p_ind_med] = 1. - load.prob #*forecast_quality[tau]
        else:
            probs[sysop.T, p_ind_0, p_ind_base] = 1. - load.prob #*forecast_quality[tau]
            probs[sysop.T, p_ind_0, p_ind_med] = load.prob #*forecast_quality[tau]
        # Future prices
        for tau in range(sysop.T+2,runset.mpc+1):
            try:
                cong_next = cong_act_vec[tau]
            except:
                import pdb; pdb.set_trace()
                import sys; sys.exit('No congestion forecast available')
            # doesn't depend on previous cong
            if (cong_next == 0.):
                probs[tau-1,p_ind_base,p_ind_base] = load.prob #*forecast_quality[tau]
                probs[tau-1,p_ind_med,p_ind_base] = load.prob #*forecast_quality[tau]
                probs[tau-1,p_ind_base,p_ind_med] = 1.-load.prob #*forecast_quality[tau] # doesn't depend on previous cong
                probs[tau-1,p_ind_med,p_ind_med] = 1. - load.prob #*forecast_quality[tau]
            else:
                probs[tau-1,p_ind_base,p_ind_base] = 1.-load.prob #*forecast_quality[tau]
                probs[tau-1,p_ind_med,p_ind_base] = 1. - load.prob #*forecast_quality[tau]
                probs[tau-1,p_ind_base,p_ind_med] = load.prob #*forecast_quality[tau]
                probs[tau-1,p_ind_med,p_ind_med] = load.prob #*forecast_quality[tau]
    dict_env['probs'] = probs
    return dict_env, sysop

# Perfect forecasts as of 2021/05/07
def get_probs_policy_perfect2(df_data,probs,sysop,load,runset,t,dict_env):
    #Prices in time
    price_vec = df_data['Price'].loc[t:t+sysop.T].to_list()
    # Congestion in time
    cong_for_vec = df_data['Congestion_for'].loc[t:(t+sysop.T)].to_list()
    cong_act_vec = df_data['Congestion'].loc[(t+sysop.T+1):(t + runset.mpc)].to_list()
    i = len(cong_for_vec)
    for cong in cong_act_vec:
        print(i)
        cong_for_vec += [np.random.choice([cong,1-cong],p=[forecast_quality[i]*load.prob,1.-forecast_quality[i]*load.prob])]
        i += 1
    #Possible prices
    price_temp = np.unique(df_data['Price'].loc[t:t+sysop.T])
    price_array = price_temp.reshape(price_temp.shape[0],1)
    if not 1.0 in price_array:
        price_array = np.vstack((np.ones((1,1)),price_array))
    else:
        #Check that 1.0 is at first position of the price vector
        if price_array[0][0] == 1.0:
            pass
        elif price_array[-1][0] == 1.0:
            price_array = np.vstack((np.ones((1,1)),price_array[:-1,:]))
        else:
            import pdb; pdb.set_trace()
    if price_array.shape[0] == 1: # if only base price
        price_med = 1.3 # hard-coded
        price_array = np.vstack((price_array,np.ones((1,1))*price_med))
    assert price_array[0][0] == 1.0, print('First price is not baseprice')
    sysop.p = price_array
    #Recreate probs
    probs = np.zeros((runset.mpc,sysop.p.shape[0],sysop.p.shape[0]))
    p_ind_0 = np.argwhere(price_vec[0] == price_array)[0][0]
    # Notification period : prices are known
    for tau in range(1,sysop.T+1):
        try:
            p_ind_next = np.argwhere(price_vec[tau] == price_array)[0][0]
        except:
            import pdb; pdb.set_trace()
        probs[tau-1,p_ind_0,p_ind_next] = 1.0
        p_ind_0 = p_ind_next
    # Always index 0 and the medium p_cong OR the last p_cong if applicable
    p_ind_base = 0
    # Find median price to reduce complexity of optimization
    if price_array.shape[0]%2 == 0:
        price_med = median(price_array[1:])
    else:
        price_med = median(price_array)
    p_ind_med = np.argwhere(price_med[0] == price_array)[0][0]
    assert p_ind_base != p_ind_med, print('base and medium price are identical')
    if sysop.T < runset.mpc:
        # First split
        cong_for = cong_for_vec[sysop.T+1]
        if cong_for == 0.0:
            probs[sysop.T, p_ind_0, p_ind_base] = load.prob
            probs[sysop.T, p_ind_0, p_ind_med] = 1. - load.prob
        else:
            probs[sysop.T, p_ind_0, p_ind_base] = 1. - load.prob
            probs[sysop.T, p_ind_0, p_ind_med] = load.prob
        # Future prices
        for tau in range(sysop.T+2,runset.mpc+1):
            try:
                cong_for = cong_for_vec[tau]
            except:
                import pdb; pdb.set_trace()
                import sys; sys.exit('No congestion forecast available')
            # doesn't depend on previous cong
            if (cong_for == 0.):
                probs[tau-1,p_ind_base,p_ind_base] = load.prob
                probs[tau-1,p_ind_med,p_ind_base] = load.prob
                probs[tau-1,p_ind_base,p_ind_med] = 1.-load.prob # doesn't depend on previous cong
                probs[tau-1,p_ind_med,p_ind_med] = 1. - load.prob
            else:
                probs[tau-1,p_ind_base,p_ind_base] = 1.-load.prob
                probs[tau-1,p_ind_med,p_ind_base] = 1. - load.prob
                probs[tau-1,p_ind_base,p_ind_med] = load.prob
                probs[tau-1,p_ind_med,p_ind_med] = load.prob
    dict_env['probs'] = probs
    return dict_env, sysop

# ToU expectations of load operators
def get_probs_policy_ToU(df_data, probs, sysop, load, runset, t, dict_env):
    #Prices in time
    price_vec = df_data['Price'].loc[t:t+sysop.T].to_list()
    cong_for_vec = df_data['event_ToU'].loc[t:(t+runset.mpc+1)].to_list()
    # Possible prices
    price_temp = np.unique(df_data['Price'].loc[t:t + sysop.T])
    #price_temp = np.delete(price_temp, np.where(price_temp == 1.)) # introduced for price deviations up and downwards
    price_array = price_temp.reshape(price_temp.shape[0], 1)
    if not 1.0 in price_array:
        price_array = np.vstack((np.ones((1, 1)), price_array))
    else:
        # Check that 1.0 is at first position of the price vector
        if price_array[0][0] == 1.0:
            pass
        elif price_array[-1][0] == 1.0:
            price_array = np.vstack((np.ones((1, 1)), price_array[:-1, :]))
        else:
            import pdb;
            pdb.set_trace()
    if price_array.shape[0] == 1:  # if only base price
        price_med = 1.3  # hard-coded
        price_array = np.vstack((price_array, np.ones((1, 1)) * price_med))
    assert price_array[0][0] == 1.0, print('First price is not baseprice')
    sysop.p = price_array
    #Recreate probs
    probs = np.zeros((runset.mpc,sysop.p.shape[0],sysop.p.shape[0]))
    p_ind_0 = np.argwhere(price_vec[0] == price_array)[0][0]
    # Notification period : prices are known
    for tau in range(1,sysop.T+1):
        try:
            p_ind_next = np.argwhere(price_vec[tau] == price_array)[0][0]
        except:
            print('')
        probs[tau-1,p_ind_0,p_ind_next] = 1.0
        p_ind_0 = p_ind_next
    # Always index 0 and the medium p_cong OR the last p_cong if applicable
    p_ind_base = 0
    # Find median price to reduce complexity of optimization
    if price_array.shape[0]%2 == 0:
        price_med = median(price_array[1:])
    else:
        price_med = median(price_array)
    try:
        p_ind_med = np.argwhere(price_med[0] == price_array)[0][0]
    except:
        import pdb; pdb.set_trace()
    assert p_ind_base != p_ind_med, print('Base and med price index are identical')
    if sysop.T < runset.mpc:
        # First split
        cong_for = cong_for_vec[sysop.T+1]
        if cong_for == 0.0:
            probs[sysop.T, p_ind_0, p_ind_base] = load.prob
            probs[sysop.T, p_ind_0, p_ind_med] = 1. - load.prob
        else:
            probs[sysop.T, p_ind_0, p_ind_base] = 1. - load.prob
            probs[sysop.T, p_ind_0, p_ind_med] = load.prob
        # Future prices
        for tau in range(sysop.T+2,runset.mpc+1):
            try:
                cong_for = cong_for_vec[tau]
            except:
                import sys; sys.exit('No congestion forecast available')
            # doesn't depend on previous cong
            if (cong_for == 0.):
                probs[tau-1,p_ind_base,p_ind_base] = load.prob
                probs[tau-1,p_ind_med,p_ind_base] = load.prob
                probs[tau-1,p_ind_base,p_ind_med] = 1.-load.prob # doesn't depend on previous cong
                probs[tau-1,p_ind_med,p_ind_med] = 1. - load.prob
            else:
                probs[tau-1,p_ind_base,p_ind_base] = 1.-load.prob
                probs[tau-1,p_ind_med,p_ind_base] = 1. - load.prob
                probs[tau-1,p_ind_base,p_ind_med] = load.prob
                probs[tau-1,p_ind_med,p_ind_med] = load.prob
    dict_env['probs'] = probs
    return dict_env, sysop