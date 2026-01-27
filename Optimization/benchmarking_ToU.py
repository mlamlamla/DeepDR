import pandas as pd
import numpy as np
import time
from Classes.load import Load
from Classes.sysop import SysOp
from Classes.runset import RunSet
import tools as tools
from benchmarking import get_R_givenpolicy

# Systematically tries fixed prices during event times
def grid_search(results, settings, run, scenario, ind):
    save_ts = False

    # Get weights
    ind_code = "{:02d}".format(int(scenario)) + '_' + "{:04d}".format(int(ind))

    # Get framework prices
    df_data_noDR = pd.read_csv(results + '/' + ind_code + '_df_data_noDR.csv', index_col=[0])
    p_noDR =  df_data_noDR['Price'].mean() # no DR
    av_R_noDR = df_data_noDR['Rewards'].mean()
    df_rewards = pd.DataFrame(index=[p_noDR],columns=['R'],data=av_R_noDR)
    p_max = settings['max_price']

    poss_prices = list(np.linspace(1.0, df_data_noDR['price_WS_for'].quantile(.99), 10))[1:]

    # Coarse grid
    for p_inner in poss_prices:
        if abs(p_noDR - p_inner) > 0.05:
            print(p_inner)
            R = evaluate_p(results, settings,run,scenario,ind, df_data_noDR, p_inner,save_ts=save_ts)
            df = pd.DataFrame(index=[round(p_inner,3)], columns=['R'], data=R)
            df_rewards = df_rewards.append(df)

    # Get max and zoom into left and right laying prices
    df_rewards.sort_index(inplace=True)
    max_ind = df_rewards.loc[df_rewards['R'] == df_rewards['R'].max()].index[0]
    max_ind_pos =  list(df_rewards.index).index(max_ind)
    if max_ind_pos == 0:
        left_ind = df_rewards.index[0]
        right_ind = df_rewards.index[1]
    elif max_ind_pos == (len(df_rewards.index) - 1):
        left_ind = df_rewards.index[-2]
        right_ind = df_rewards.index[-1]
    else:
        left_ind = df_rewards.index[max_ind_pos-1]
        right_ind = df_rewards.index[max_ind_pos+1]

    # Next round
    print('Zoom in')
    for p_inner in np.linspace(left_ind,right_ind,7)[1:-1]:
        if not p_inner in list(df_rewards.index):
            print(p_inner)
            R = evaluate_p(results, settings,run,scenario,ind,df_data_noDR,p_inner,save_ts=save_ts)
            df = pd.DataFrame(index=[round(p_inner,3)], columns=['R'], data=R)
            df_rewards = df_rewards.append(df)

    df_rewards.to_csv(results + '/' + ind_code + '_ToU_gridsearch_smart.csv')
    return

# Evaluates selected p
def evaluate_p(results, settings,run,scenario,ind,df_data_noDR,p_inner,save_ts=False):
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
    sysop = SysOp(data=None, p=np.ones((1, 0)), T=24, exp=settings['SO_exp'], period=24,
                  DRtype='L', min_price=min_price, max_price=max_price)  # hard-coded L for load reduction
    prob_for = settings['prob_correctevent']  # forecasting quality
    penalty = settings['penalty']
    penalty_0 = settings['penalty_0']

    """Evaluate optimal ToU policy"""

    df_data = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_test.csv', index_col=[0]) #.loc[:(settings['no_periods'] +24)]
    df_data['Rewards'] = 0.0 #reset
    df_data['Price'] = 1.0  # reset
    df_data['event_for'] = df_data['event_ToU']
    av_R_inner, a, b, c, d, df_data_inner, df_load_inner = get_R_givenpolicy(df_data,df_data_noDR,runset,sysop,prob_for,p_inner,load,dict_load,congestion_type,penalty,penalty_0,settings,no_periods=settings['no_periods'])

    if save_ts:
        df_data_inner = df_data_inner.loc[:(settings['no_periods']-1)] #be
        df_data_inner = df_data_inner.merge(df_load_inner,left_index=True,right_index=True)
        df_data_inner.to_csv(results+'/'+ind_code+'_df_data_ToU_'+str(round(p_inner,3))+'.csv')

    return av_R_inner

# Computes welfare
def calculate_welfare(df_results, results, s_settings,run,scenario,ind):
    ind_code = "{:02d}".format(int(scenario)) + '_' + "{:04d}".format(int(ind))
    df_costmatrix = pd.read_csv(results + '/' + ind_code + '_df_data_noDR.csv',index_col=[0])

    # Establish cost matrix for inter and non-inter
    dict_load = tools.list_flextypes('Input_Data/' + s_settings['flex_file'])
    if s_settings['inter_share'] > 0.0:
        list_inter = dict_load['list_inter']
        cols_inter = ['Inter_I' + str(i) + '_' + str(l.duration) + '_' + str(l.power[:4]) + '_' + str(l.start) + '_' + str(l.end) for
                i, l in zip(range(len(list_inter)), list_inter)]
    else:
        list_inter = []
        cols_inter = []
    if (1.0 - s_settings['el_share'] - s_settings['inter_share']) > 0.0:
        list_shift = dict_load['list_shift']
        cols_shift = ['Shift_S' + str(i) + '_' + str(l.duration) + '_' + str(l.power[:4]) + '_' + str(l.start) + '_' + str(l.end) for
                i, l in zip(range(len(list_shift)), list_shift)]
    else:
        list_shift = []
        cols_shift = []

    cols_els = []
    for col in df_costmatrix.columns:
        if 'CAISO' in col:
            cols_els += [col]

    df_costmatrix = df_costmatrix[cols_inter + cols_shift]

    list_lp = list_inter + list_shift
    cols_lp = cols_inter + cols_shift
    for inter,col in zip(list_lp,cols_lp):
        start = inter.start
        end = inter.end
        vec_power = inter.power[:-1]
        vec_cost = inter.costs[:-1]
        j = 0
        for cost in vec_cost:
            df_costmatrix[col].loc[df_costmatrix.index%24 == (start+j)] = cost
            j += 1

    # Prepare results
    df_welfare = pd.DataFrame(index=df_costmatrix.index)

    # no DR
    df_noDR = pd.read_csv(results + '/' + ind_code + '_df_data_noDR.csv', index_col=[0])
    df_welfare['noDR_proccost'] = df_noDR['agg_load']*df_noDR['price_WS']
    price_noDR = df_noDR['Price'].mean()
    df_welfare['noDR_elcost'] = 0.0
    df_welfare['noDR_lpcost'] = 0.0
    for col_inter in cols_lp:
        df_welfare['noDR_lpcost'] += df_noDR[col_inter]*df_costmatrix[col_inter]

    # opt pricing
    df_optDR = pd.read_csv(results + '/' + ind_code + '_df_data_optpolicy.csv', index_col=[0])
    df_welfare['optDR_proccost'] = df_optDR['agg_load'] * df_optDR['price_WS']
    df_welfare['optDR_elcost'] = (df_optDR['Price'] + price_noDR)/2 * (df_noDR[cols_els].sum(axis=1) - df_optDR[cols_els].sum(axis=1))
    df_welfare['optDR_lpcost'] = 0.0
    for col in cols_lp:
        df_welfare['optDR_lpcost'] += df_optDR[col] * df_costmatrix[col]

    # opt ToU
    df_optToU_grid = pd.read_csv(results + '/' + ind_code + '_ToU_gridsearch_smart.csv', index_col=[0])
    opt_price = df_optToU_grid.loc[df_optToU_grid['R'] == df_optToU_grid['R'].max()].index[0]

    evaluate_p(results, s_settings, run, scenario, ind, df_noDR, opt_price, save_ts=True)
    df_optToU = pd.read_csv(results + '/' + ind_code + '_df_data_ToU_' + str(round(opt_price,3)) +'.csv', index_col=[0])

    df_welfare['optToU_proccost'] = df_optToU['agg_load'] * df_optToU['price_WS']
    df_welfare['optToU_elcost'] = (df_optToU['Price'] + price_noDR) / 2 * (
            df_noDR[cols_els].sum(axis=1) - df_optToU[cols_els].sum(axis=1))
    df_welfare['optToU_lpcost'] = 0.0
    for col in cols_lp:
        df_welfare['optToU_lpcost'] += df_optToU[col] * df_costmatrix[col]

    df_welfare.to_csv(results + '/' + ind_code + '_welfare.csv')
    return
