# -*- coding: utf-8 -*-Different prices in actual and ind notation
"""
Evaluates performance of DR programs under different prices
"""
import sys
import math
import pandas as pd
import numpy as np
from tqdm import tqdm

from el_optimization import initialize_el, get_env_dict
import sto_optimization as stoO
import lp_optimization as lpO

from process_design import get_probs_policy_ToU, get_probs_policy, get_probs_policy_perfect, ToU, ToU_start, ToU_end, generate_cong_rnd, generate_cong_ToU

import RL_design

cols_data = ['price_WS', 'price_WS_for', 'event', 'event_for', 'event_ToU', 'inel_load', 'inel_load_for',
             'load_threshold', 'Price', 'Rewards']

# Evaluates ToU benchmark
def eval_ToUprice(results,run,ind_code,no_periods,av_R_noDR,poss_prices,runset,sysop,prob_for,load,dict_load,penalty,penalty_0, settings,alpha,beta,gamma,delta):
    print('Find optimal fixed price policy during ToU')
    horizon_var = sysop.T
    sysop.T = 24 # under ToU, price changes are known a priori
    av_R_min = av_R_noDR
    p_inner_min = 1.0
    congestion_type = sysop.DRtype

    # Identify optimizing fixed ToU price
    n = 0
    N = 24*math.floor((settings['convergence']/24)/len(poss_prices)) #df should be this length + 24 proceeding periods
    df_data_training = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_training.csv', index_col=[0]) #.loc[:settings['convergence']]
    df_data_noDR = pd.read_csv(results + '/' + ind_code + '_df_data_noDR.csv',
                                   index_col=[0])  # .loc[:settings['convergence']]
    ind_0 = df_data_training.index[0]
    # Set cong_forecast according to ToU times
    df_data_training['event_for'] = df_data_training['event_ToU']
    df_data_training['Price'] = 1.
    df_data_training['Rewards'] = 0.0
    # Sequentially going through potential fixed prices: only use share of training data
    for p_inner in poss_prices:
        df_data_training_inner = pd.DataFrame(index=df_data_training.index, columns=cols_data, data=df_data_training[cols_data])
        df_data_training_inner = df_data_training_inner.loc[(n-24):(n+N)] #only train on fraction of the dataset
        df_data_training_inner.index = range(ind_0,ind_0+len(df_data_training_inner))
        df_data_training_inner['Price'] = 1.0 #reseteval_fixedonlineprice
        df_data_training_inner['Price_f'] = -1.0 #reset
        df_data_training_inner['Rewards'] = 0.0 #reset
        # Evaluate policy
        if (len(df_data_training_inner) - sysop.T -1 - 24) > 0:
            av_R_inner, a, b, c, d, df_data_inner, df_load_inner = get_R_givenpolicy(df_data_training_inner,df_data_noDR,runset,sysop,prob_for,p_inner,load,dict_load,congestion_type,penalty,penalty_0,settings,alpha,beta,gamma=gamma,delta=delta,no_periods=(len(df_data_training_inner) - sysop.T -1 - 24))
        else:
            print('Error : Evaluation period is 0')
            break
        # Evaluate tested fixed price policy on `training set'
        if av_R_inner > av_R_min:
            av_R_min = av_R_inner
            p_inner_min = p_inner
        print(p_inner)
        print(av_R_inner)
        n += N
    if p_inner_min == 1.0 or p_inner_min == max(poss_prices):
        print('Presumably no inner solution')

    # Evaluate for minimizing price based on test data
    df_data = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_test.csv', index_col=[0]) #.loc[:(settings['no_periods'] +24)]
    df_data['Rewards'] = 0.0 #reset
    df_data['Price'] = 1.0  # reset
    # Forecasted congestion corresponds to ToU hours
    df_data['event_for'] = df_data['event_ToU']
    av_R_inner, a, b, c, d, df_data_inner, df_load_inner = get_R_givenpolicy(df_data,df_data_noDR,runset,sysop,prob_for,p_inner_min,load,dict_load,congestion_type,penalty,penalty_0,settings,alpha,beta,gamma=gamma,delta=delta,no_periods=settings['no_periods'])
    print('Minimizing fixed price during ToU is '+str(p_inner_min)+' at reward of '+str(av_R_inner))
    print('Rewards reduction under ToU with fixed price (should be negative!)): '+str(100*(av_R_inner-av_R_noDR)/av_R_noDR))
    df_data_inner = df_data_inner.loc[:(settings['no_periods']-1)] #be
    df_data_inner = df_data_inner.merge(df_load_inner,left_index=True,right_index=True)
    df_data_inner.to_csv(results+'/'+ind_code+'_df_data_ToU_fixed_smart.csv')
    sysop.T = horizon_var
    return av_R_inner, a, b, c, d, df_data_inner, df_load_inner, p_inner_min

# Calculate scaling factors alpha/beta/gamma/delta for given shares in portfolio
def calculate_loadshares(settings,list_el,els,list_sto,stos,list_lp):
    p_max = settings['P_max']
    el_share = settings['el_share']
    sto_share = settings['sto_share']
    inter_share = settings['inter_share']
    assert (el_share + inter_share) <= 1

    # Els
    if len(list_el) > 0:
        el_max = els[:, :, 0].sum(axis=0).max()
    else:
        el_max = 0.0
    # LPs
    # print('inter_max and shift_max are hard coded to 100%!!!')
    inter_max = 100.0
    shift_max = 100.0
    # Storage
    if len(list_sto) > 0:
        sto_ramp = stos[:, 1].sum() / 100  # Total sto volumne
    else:
        sto_ramp = 0.0

    # Calculate shares
    if el_max > 0.0:
        alpha = el_share * p_max / el_max
    else:
        alpha = 0.0
    if sto_ramp > 0.0:
        beta = sto_share * p_max / sto_ramp
    else:
        beta = 0.0
    if inter_max > 0.0:
        gamma = inter_share * p_max / inter_max
    else:
        gamma = 0.0
    if (shift_max > 0.0) and (len(list_lp) > 0):
        delta = (1.0 - el_share - inter_share) * p_max / shift_max
    else:
        delta = 0.0
    return alpha, beta, gamma, delta

# Takes demand function and returns the optimal price
# Used in online_paramopt_corr.py
def get_R_optparampolicy(df_data, df_data_noDR, runset, sysop, prob_for, load, dict_load, congestion_type, penalty, penalty_0, settings, alpha=None, beta=None, gamma=None, delta=None, no_periods=8760):

    # Newly initialize loads
    list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM = stoO.initialize_sto(
        dict_load, df_data, runset, True)
    list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC = lpO.initialize_lp(
        dict_load, df_data, runset, True)
    list_el, df_sol_el, els = initialize_el(
        dict_load, df_data, runset, True, sysop)
    dict_env = get_env_dict(list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM,
                            list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC, list_el, df_sol_el, els)
    dict_env['probs'] = np.ones(
        (runset.mpc, sysop.p.shape[0], sysop.p.shape[0]))

    """Calculate scaling"""
    if not alpha and not beta:
        alpha, beta, gamma, delta = calculate_loadshares(settings, list_el, els, list_sto, stos, list_lp)

    """Start simulation"""
    for t in tqdm(range(min(no_periods, len(df_data) - 24))):

        """ Get price vector """
        df_data_rel = df_data.loc[t:(t + sysop.T)].copy()
        sysop.p = np.unique(df_data_rel['Price']).reshape(
            np.unique(df_data_rel['Price']).shape[0], 1)

        """ Get price expectations """
        dict_env['df_data'] = df_data
        if load.exp == 'myopic':
            dict_env, sysop = get_probs_policy(
                df_data, dict_env['probs'], sysop, load, runset, t, dict_env)
        elif load.exp == 'perfect':
            dict_env, sysop = get_probs_policy_perfect(
                df_data, dict_env['probs'], sysop, load, runset, t, dict_env)
        elif load.exp == 'ToU':
            # under ToU (only expect congestion during ToU period)
            dict_env, sysop = get_probs_policy_ToU(
                df_data, dict_env['probs'], sysop, load, runset, t,dict_env)  # Get past vec_flex from env, and next action specifically and not from data

        probs = dict_env['probs']

        """Dispatch decisions in t"""
        p_net = df_data_rel['Price'].loc[t]
        p_ind_0 = np.where(sysop.p == p_net)[0][0]
        assert p_net == sysop.p[p_ind_0][0], print('Price does not match prob vector')
        nextIsNewDay = ((t + 1) % 24 == 0)
        # Agg load initialization
        load_agg = 0.0
        #Storage
        if beta > 0.:
            V = stoO.update_storage_stoch(
                Chsto, stos, p_ind_0, sysop.p, probs, 0, shape0, shapeM, ineff_M_90)
            df_sol_sto, stos = stoO.get_optaction_sep(
                stos, V, df_sol_sto, p_net, t)
            load_agg += beta*df_sol_sto.loc[t].sum()
        #Interruptibles and Shiftables
        if ((gamma + delta) > 0) and (len(list_lp) > 0):
            try:
                last_period = lps[lps[:, 1] < (t+1), :][:, 2].max()
            except:
                last_period = 0  # if no load is active yet
            if last_period >= t:
                V = lpO.update_lp(Ch, shapeC, lps, p_ind_0,
                                  sysop.p, probs, t, t, last_period)
                df_sol_inter, df_sol_shift, lps = lpO.get_optaction_sep(
                    lps, list_lp, V, df_sol_inter, df_sol_shift, list_lp[0].repeat, p_net, t)
            else:
                df_sol_inter = df_sol_inter.append(pd.DataFrame(
                    index=[t], columns=df_sol_inter.columns, data=[[0.0]*len(df_sol_inter.columns)]))
                df_sol_shift = df_sol_shift.append(pd.DataFrame(
                    index=[t], columns=df_sol_shift.columns, data=[[0.0]*len(df_sol_shift.columns)]))
            if gamma > 0:
                load_agg += gamma*df_sol_inter.loc[t].sum()
            if delta > 0:
                load_agg += delta*df_sol_shift.loc[t].sum()
            if nextIsNewDay:
                lps[:, 1] += list_lp[0].repeat
                lps[:, 2] += list_lp[0].repeat
                lps[:, 3] = 0
        #Elastic
        if alpha > 0.:
            tau = (t-df_data.index[0]) % els.shape[1]
            # Price adjustment
            if (p_net - 1.0) > 0.0:  # reduction in load  #L_t, d_price, d_demand, eff_d_price (temp), L_net (temp)
                # effective price increase (if high price increase, take price increase where load drops to 0)
                try:
                    dict_env['els'][:, tau, 3] = np.minimum(p_net,
                                                        1. + abs(sysop.max_price - 1.0) * dict_env['els'][:, tau, 1]) - 1.
                except:
                    print(tau)
                    sys.exit('No such index')
                # calculate net load
                dict_env['els'][:, tau, 4] = (1. - dict_env['els'][:, tau, 3] / (
                            1. + abs(sysop.max_price - 1.0) * dict_env['els'][:, tau, 1] - 1.)) * dict_env['els'][:, tau, 0]
            else:  # Increase in load
                # effective price decrease (if high price increase, take price increase where load drops to 0)
                dict_env['els'][:, tau, 3] = np.maximum(p_net,
                                                        1. - abs(sysop.max_price - 1.0) * dict_env['els'][:, tau, 1]) - 1.
                # calculate net load
                dict_env['els'][:, tau, 4] = (1 + dict_env['els'][:, tau, 3] / (
                            1. - abs(sysop.max_price - 1.0) * dict_env['els'][:, tau, 1] - 1.)) * dict_env['els'][:, tau, 0]
            #Save result
            df_sol_el.loc[t] = els[:, tau, 4]
            load_agg += alpha*df_sol_el.loc[t].sum()

        # Add inelastic load
        load_agg += df_data_rel['inel_load'].loc[t]
        df_data.at[t, 'agg_load'] = load_agg

        """SO costs r"""

        df_data, R, R_alt = RL_design.determine_reward(
            sysop, t, df_data, df_data_noDR, penalty, penalty_0, p_net, is_noDR=False)

    """Calculate average reward/SO cost"""
    av_R = df_data['Rewards'].loc[0:t].sum()/no_periods

    """Merge individual load data"""
    #Scale
    df_sol_el = alpha*df_sol_el
    df_sol_sto = beta*df_sol_sto
    df_sol_inter = gamma*df_sol_inter
    df_sol_shift = delta*df_sol_shift
    #Rename
    for col in df_sol_shift.columns:
        df_sol_shift.rename(columns={col: 'Shift_'+col}, inplace=True)
    for col in df_sol_inter.columns:
        df_sol_inter.rename(columns={col: 'Inter_'+col}, inplace=True)
    #Merge
    df_load = pd.DataFrame(index=range(no_periods))
    if alpha > 0.:
        df_load = df_load.merge(
            df_sol_el, left_index=True, right_index=True)
    if beta > 0.:
        df_load = df_load.merge(
            df_sol_sto, left_index=True, right_index=True)
    if gamma > 0.:
        df_load = df_load.merge(
            df_sol_inter, left_index=True, right_index=True)
    if delta > 0.:
        df_load = df_load.merge(
            df_sol_shift, left_index=True, right_index=True)

    return av_R, alpha, beta, gamma, delta, df_data, df_load

# Evaluates DR for a given price policy
def get_R_givenpolicy(df_data, df_data_noDR, runset, sysop, prob_for, actor, load, dict_load, congestion_type, penalty, penalty_0, settings, alpha=None, beta=None, gamma=None, delta=None, no_periods=8760):
    # Newly initialize loads
    list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM = stoO.initialize_sto(
        dict_load, df_data, runset, True)
    list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC = lpO.initialize_lp(
        dict_load, df_data, runset, True)
    list_el, df_sol_el, els = initialize_el(
        dict_load, df_data, runset, True, sysop)
    dict_env = get_env_dict(list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM,
                            list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC, list_el, df_sol_el, els)
    dict_env['probs'] = np.ones(
        (runset.mpc, sysop.p.shape[0], sysop.p.shape[0]))

    """Calculate scaling"""
    if not alpha and not beta:
        alpha, beta, gamma, delta = calculate_loadshares(settings, list_el, els, list_sto, stos, list_lp)

    df_data['Price_f'] = -1.
    df_data['Price'] = 1.

    if actor is None:  # no DR program
        df_data_calc = df_data.copy()
        df_data_calc['cost'] = df_data_calc['price_WS'] * df_data_calc['seasonal_load']
        cost_off = df_data_calc.loc[df_data_calc['event_ToU'] == 0]['cost'].sum()
        energy_off = df_data_calc.loc[df_data_calc['event_ToU'] == 0]['seasonal_load'].sum()
        off_peak_price = cost_off / energy_off

        cost_all = df_data_calc['cost'].sum()
        energy_all = df_data_calc['seasonal_load'].sum()
        noDR_price = cost_all / energy_all
        df_data['Price'] = noDR_price
        is_noDR = True
    else:
        is_noDR = False

    """Start simulation"""
    for t in tqdm(range(no_periods)):

        """ Choice of price """
        if actor is None:  # no DR program
            p_T = noDR_price
        elif isinstance(actor, float):  # fixed price DR program
            if df_data['event_for'].loc[t+sysop.T] == 0.0:
                p_T = 1.0  # According to policy - here: no DR
            else:
                p_T = actor
        else:  # variable DR program based on NN
            if df_data['event_for'].loc[t+sysop.T] == 0.0:
                p_T = 1.0  # According to policy - here: no DR
                p_T_f = -1.0
                df_data.at[t + sysop.T, 'Price_f'] = p_T_f
            else:
                p_T, p_T_f = RL_design.determine_price(df_data,sysop,t+ sysop.T,actor)
                if math.isnan(p_T_f):
                    import pdb; pdb.set_trace()
                try:
                    df_data.at[t + sysop.T, 'Price_f'] = p_T_f
                except:
                    df_data['Price_f'] = -1.
                    df_data.at[t + sysop.T, 'Price_f'] = p_T_f
        df_data.at[t+sysop.T, 'Price'] = p_T

        """ Establish customers' price expectations over next 24 hours """
        df_data_rel = df_data.loc[t:(t + sysop.T)].copy()
        sysop.p = np.unique(df_data_rel['Price']).reshape(
            np.unique(df_data_rel['Price']).shape[0], 1)
        if actor is None: # no DR
            probs = np.ones((runset.mpc, 1, 1))
        else:
            dict_env['df_data'] = df_data
            if load.exp == 'myopic':
                dict_env, sysop = get_probs_policy(
                    df_data, dict_env['probs'], sysop, load, runset, t, dict_env)
            elif load.exp == 'perfect':
                dict_env, sysop = get_probs_policy_perfect(
                    df_data, dict_env['probs'], sysop, load, runset, t, dict_env)
            elif load.exp == 'ToU':
                # under ToU (only expect congestion during ToU period)
                dict_env, sysop = get_probs_policy_ToU(
                    df_data, dict_env['probs'], sysop, load, runset, t,dict_env)  # Get past vec_flex from env, and next action specifically and not from data

            probs = dict_env['probs']

        """Dispatch decisions in t"""
        p_net = df_data_rel['Price'].loc[t]
        p_ind_0 = np.where(sysop.p == p_net)[0][0]
        assert p_net == sysop.p[p_ind_0][0], print('Price does not match prob vector')
        nextIsNewDay = ((t + 1) % 24 == 0)
        # Agg load initialization
        load_agg = 0.0
        #Storage
        if beta > 0.:
            V = stoO.update_storage_stoch(
                Chsto, stos, p_ind_0, sysop.p, probs, 0, shape0, shapeM, ineff_M_90)
            df_sol_sto, stos = stoO.get_optaction_sep(
                stos, V, df_sol_sto, p_net, t)
            load_agg += beta*df_sol_sto.loc[t].sum()
        #Interruptibles and Shiftables
        if ((gamma + delta) > 0) and (len(list_lp) > 0):
            try:
                last_period = lps[lps[:, 1] < (t+1), :][:, 2].max()
            except:
                last_period = 0  # if no load is active yet
            if last_period >= t:
                V = lpO.update_lp(Ch, shapeC, lps, p_ind_0,
                                  sysop.p, probs, t, t, last_period)
                df_sol_inter, df_sol_shift, lps = lpO.get_optaction_sep(
                    lps, list_lp, V, df_sol_inter, df_sol_shift, list_lp[0].repeat, p_net, t)
            else:
                df_sol_inter = df_sol_inter.append(pd.DataFrame(
                    index=[t], columns=df_sol_inter.columns, data=[[0.0]*len(df_sol_inter.columns)]))
                df_sol_shift = df_sol_shift.append(pd.DataFrame(
                    index=[t], columns=df_sol_shift.columns, data=[[0.0]*len(df_sol_shift.columns)]))
            if gamma > 0:
                load_agg += gamma*df_sol_inter.loc[t].sum()
            if delta > 0:
                load_agg += delta*df_sol_shift.loc[t].sum()
            if nextIsNewDay:
                lps[:, 1] += list_lp[0].repeat
                lps[:, 2] += list_lp[0].repeat
                lps[:, 3] = 0
        #Elastic
        if alpha > 0.:
            tau = (t-df_data.index[0]) % els.shape[1]
            # Price adjustment
            if (p_net - 1.0) > 0.0:  # reduction in load  #L_t, d_price, d_demand, eff_d_price (temp), L_net (temp)
                # effective price increase (if high price increase, take price increase where load drops to 0)
                try:
                    dict_env['els'][:, tau, 3] = np.minimum(p_net,
                                                        1. + abs(sysop.max_price - 1.0) * dict_env['els'][:, tau, 1]) - 1.
                except:
                    print(tau)
                    sys.exit('No such index')
                # calculate net load
                dict_env['els'][:, tau, 4] = (1. - dict_env['els'][:, tau, 3] / (
                            1. + abs(sysop.max_price - 1.0) * dict_env['els'][:, tau, 1] - 1.)) * dict_env['els'][:, tau, 0]
            else:  # Increase in load
                # effective price decrease (if high price increase, take price increase where load drops to 0)
                dict_env['els'][:, tau, 3] = np.maximum(p_net,
                                                        1. - abs(sysop.max_price - 1.0) * dict_env['els'][:, tau, 1]) - 1.
                # calculate net load
                dict_env['els'][:, tau, 4] = (1 + dict_env['els'][:, tau, 3] / (
                            1. - abs(sysop.max_price - 1.0) * dict_env['els'][:, tau, 1] - 1.)) * dict_env['els'][:, tau, 0]
            #Save result
            df_sol_el.loc[t] = els[:, tau, 4]
            load_agg += alpha*df_sol_el.loc[t].sum()

        # Add inelastic load
        load_agg += df_data_rel['inel_load'].loc[t]
        df_data.at[t, 'agg_load'] = load_agg

        """SO costs r"""

        df_data, R, R_alt = RL_design.determine_reward(
            sysop, t, df_data, df_data_noDR, penalty, penalty_0, p_net, is_noDR=is_noDR)

    """Calculate average reward/SO cost"""
    av_R = df_data['Rewards'].loc[0:t].sum()/no_periods

    """Merge individual load data"""
    #Scale
    df_sol_el = alpha*df_sol_el
    df_sol_sto = beta*df_sol_sto
    df_sol_inter = gamma*df_sol_inter
    df_sol_shift = delta*df_sol_shift
    #Rename
    for col in df_sol_shift.columns:
        df_sol_shift.rename(columns={col: 'Shift_'+col}, inplace=True)
    for col in df_sol_inter.columns:
        df_sol_inter.rename(columns={col: 'Inter_'+col}, inplace=True)
    #Merge
    df_load = pd.DataFrame(index=range(no_periods))
    if alpha > 0.:
        df_load = df_load.merge(
            df_sol_el, left_index=True, right_index=True)
    if beta > 0.:
        df_load = df_load.merge(
            df_sol_sto, left_index=True, right_index=True)
    if gamma > 0.:
        df_load = df_load.merge(
            df_sol_inter, left_index=True, right_index=True)
    if delta > 0.:
        df_load = df_load.merge(
            df_sol_shift, left_index=True, right_index=True)

    return av_R, alpha, beta, gamma, delta, df_data, df_load