# Prepares, defines, amd runs DDPG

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

import math
import random

import RL_design
import process_design
import benchmarking

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior() 

from ReplayBuffer import ReplayBuffer_Exp
from ActorNetwork_3 import ActorNetwork
from CriticNetwork import CriticNetwork

# global parameters
M = 100000
prec = 3
prec_prices = 1
   
# Main function
def DDPG(results,settings,run,scenario,ind):
    t0 = time.time()
    random.seed(int(scenario))

    # Label for file saving
    ind_code = "{:02d}".format(int(scenario))+'_'+"{:04d}".format(int(ind))
    
    """Unpack settings"""

    print('Unpack settings')

    runset = RunSet(mpc=24, folder=results, use_olddir=True, rpl_files=True)

    # Load characteristics
    dict_load = tools.list_flextypes('Input_Data/'+settings['flex_file'])
    load = Load(ID=settings['Load_ID'], exp=settings['exp'], prob=settings['Load_prob']) #'00' flexibly adapts a zero load profile to SysOp data

    # Characteristics of DR policy
    min_price = 1.0
    df_data_max = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_test.csv', index_col=[0])
    max_price = df_data_max['price_WS_for'].max() # Bounded by maximum wholesale market price

    # System characteristics
    inel_share = settings['inel_share']  # Share of inelastic load: currently NOT USED
    congestion_type = 'L'  # load reduction only/no curtailment of RES
    C_share = settings['C_share']  # if C_share = 999, wholesale market scenario/no congestion: NOT USED
    sysop = SysOp(data=None, p=np.ones((1, 0)), T=int(settings['T']), exp=settings['SO_exp'], period=24,
                  DRtype='L', min_price=min_price, max_price=max_price) # hard-coded L for load reduction
    prob_for = settings['prob_correctevent'] # forecasting quality

    ### Learning

    # Transfer learning
    try:
        transfer_model_id = int(settings['transfer_model_id'])
    except:
        transfer_model_id = None  # No transfer learning

    # RL parameter
    NN_a_temp = settings['NN_a'].split(',')
    NN_a = []
    for n in NN_a_temp:
        NN_a += [int(n)]
    LRA = settings['lr_a']
    NN_c_temp = settings['NN_c'].split(',')
    NN_c = []
    for n in NN_c_temp:
        NN_c += [int(n)]
    LRC = settings['lr_c']  
    sigma = settings['sigma']
    GAMMA = settings['gamma'] #for Q updating
    TAU = settings['tau']
    BATCH_SIZE = int(settings['batch_size'])
    WARM_UP = int(settings['warm_up'])

    # Learning period
    no_periods = int(settings['no_periods'])
    penalty = settings['penalty']  # penalty if exceeding threshold in congestion case
    penalty_0 = settings['penalty_0']  # only during learning, not during evaluation: penalty for price deviations if no congestion applies

    # Exploration
    epsilon_0 = settings['explore'] #degradation parameter for exploration probability
    stop_red_expl = settings['stop_red_expl'] #minimum exploration probability
    stop_cond = settings['stop_cond'] #['fixed','q_red']
    convergence_threshold = settings['convergence'] #fixed: number; q_red: %
    
    """Benchmarking: scenario without DR"""

    print('Run no DR benchmark')
    
    # Set DR scenario parameters
    df_data = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_test.csv',index_col=[0])
    df_data['event_for'] = 0 # No price changes allowed / forecasted price event event_for is always 0
    df_data['Price'] = 1. # No price deviations from 1.
    df_data['Price_f'] = -1.0 # Normalized price
    sysop.T = 24 # Use maximum time horizon to speed up simulation (under no DR, prices are fixed ahead)

    # Evaluate no DR scenario
    av_R_noDR, alpha, beta, gamma, delta, df_data_irrel, df_load = benchmarking.get_R_givenpolicy(df_data,df_data,runset,sysop,prob_for,None,load,dict_load,congestion_type,penalty,penalty_0,settings,alpha=None,beta=None,gamma=None,delta=None,no_periods=no_periods)

    # Save
    df_data.to_csv(results+'/'+ind_code+'_df_data_tmp.csv')
    df_data_save = df_data.dropna(axis=0,inplace=False)
    df_data_save = df_data_save.loc[0:no_periods-1]
    df_data_save = df_data_save.merge(df_load,left_index=True,right_index=True)
    df_data_save.to_csv(results+'/'+ind_code+'_df_data_noDR.csv')

    """Prepare online learning"""

    print('Prepare RL learning')
    
    # Define actor and critic models
    state_dim = RL_design.get_forecasted_state(df_data,0)[0].size
    sess = tf.Session() # tf.compat.v1.Session() # tf v1: tf.Session() #config
    from tensorflow.python import keras as K
    K.backend.set_session(sess)
    s_batch = RL_design.create_sbatch(state_dim,settings['p_threshold'],max_price) # create matrix of all states for testig/evaluation
    action_dim = 1  #Price (scalar)
    BUFFER_SIZE = 1000000

    # Initialize models with random weights or load existing models for transfer learning
    actor = ActorNetwork(sess, NN_a, state_dim, action_dim, BATCH_SIZE, TAU, LRA, results,scenario,transfer_model_id) 
    critic = CriticNetwork(sess, NN_c, state_dim, action_dim, BATCH_SIZE, TAU, LRC, results,scenario,transfer_model_id)
    buff = ReplayBuffer_Exp(BUFFER_SIZE)

    # Set warm up period
    if transfer_model_id is not None:
        EXPL_WARM_UP = 0
    else:
        EXPL_WARM_UP = WARM_UP

    # Derive reward baseline for stable learning
    df_data_noDR_baseline = pd.read_csv(results + '/' + ind_code + '_df_data_noDR.csv',index_col=[0])
    df_baseline = RL_design.determine_baseline(df_data_noDR_baseline)
    
    # Initialize DR agent settings
    sysop.T = int(settings['T']) # reset / T was set to 24 under no DR policy

    # Initialize loads
    list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM = stoO.initialize_sto(dict_load, df_data, runset, True)
    list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC = lpO.initialize_lp(dict_load, df_data, runset, True)
    list_el, df_sol_el, els = initialize_el(dict_load, df_data, runset, True, sysop)
    dict_env = get_env_dict(list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM, list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC, list_el, df_sol_el, els)
    dict_env['probs'] = np.ones((runset.mpc,sysop.p.shape[0],sysop.p.shape[0])) #only price 1 in the beginning
    
    # Initialize data with first time steps
    # Set default prices and rewards for overwriting
    df_data = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_training.csv',index_col=[0])
    df_data['Price_f'] = -1.
    df_data['Price'] = 1.0
    df_data[['agg_load', 'r_t']] = 0.0
    df_data['Rewards_normalized'] = 0.0

    # Previous states/outcomes
    prev_R = av_R_noDR
    
    # Get state at time step 0
    s_t, no_forward_periods, state_cols = RL_design.get_forecasted_state(df_data,0) # actual state
    s_t_for, no_forward_periods, state_cols = RL_design.get_forecasted_state(df_data,0) # forecasted state

    # Initialize learning parameters
    epsilon = epsilon_0 # Initial experimentation parameter
    converged = 0 # episodes of converged Q : for 'fixed': int
    converged_p = 0 # episodes of converged policy : for 'fixed': int
    loss = dict()
    df_R_doc = pd.DataFrame(columns=['R_evaluated'])
    R_for_list = [0.0] # *(no_forward_periods + 1) # 5 because of 4 historical prices + current reward in t
    R_Nfor_list = [0.0] # *(no_forward_periods + 1)

    """ Start online learning """

    print('Start RL')

    time_train_start = time.time()
    for t in range(10000): #max number of iterations
        if t%250 == 0:
            print('RL: '+str(t))
        
        # Determine state in t
        s_T_for, _, _ = RL_design.get_forecasted_state(df_data,t + sysop.T)
        
        # Pick next action for t+T in t
        
        # During the warm-up period : randomly
        if t < EXPL_WARM_UP:
            if df_data['event_for'].loc[t + sysop.T] == 1.0:
                price_T_f = np.random.uniform(-1.0,1.0)
                price_T = RL_design.pf_to_pt(price_T_f)
                price_T = round(price_T,1)
            else:
                price_T = 1.0
                price_T_f = -1.0
        # After the warm-up period : by recommendation of NN
        else:
            if epsilon > 0.01:
                EXPLORE = stop_red_expl
                epsilon -= 1.0 / EXPLORE
            # DR event forecasted
            if df_data['event_for'].loc[t + sysop.T] == 1.0:
                # Continuous price policy (original DDPG expl policy)
                price_opt_f, price_T_f = noise_cont_policy(actor,s_T_for,sysop,sigma,epsilon,train_indicator=1)
                price_T = RL_design.pf_to_pt(price_T_f)
                # Catch errors
                if math.isnan(price_T_f):
                    sys.exit('price_T_f is NaN')
            # No DR event forecasted
            else:
                price_T = 1.0
                price_T_f = -1.0
        # Save action to data
        df_data.at[t+sysop.T,'Price'] = price_T
        df_data.at[t+sysop.T,'Price_f'] = price_T_f

        # Evaluate intermediate performance after every Delta_T periods for current policy

        if ((t%settings['Delta_T'] == 0) and (t < (convergence_threshold-1))): # or ((ind == 0) and (t%24 == 0)):
            print('Evaluate policy in '+str(t))
            df_data_tmp = pd.read_csv('Input_Data/' + run + '_' + ind_code + '_test.csv', index_col=[0])
            av_R_tmp, _, _, _, _, df_data_tmp, df_load_tmp = benchmarking.get_R_givenpolicy(df_data_tmp,df_data_save,runset,sysop,prob_for,actor,load,dict_load,congestion_type,penalty,penalty_0,settings,alpha,beta,gamma=gamma,delta=delta,no_periods=no_periods)
            # Append to df_R_doc which gets saved at the end of training
            df_R_doc = df_R_doc.append(pd.DataFrame(index=[t],columns=df_R_doc.columns,data=[av_R_tmp]))
            df_data_tmp.to_csv(results+'/'+ind_code+'_df_data_tmp_'+str(t)+'.csv')
        
        # Check stopping criterion

        # Stop if number of max periods is reached
        if stop_cond == 'fixed':
            converged += 1
            if converged > convergence_threshold:
                print('Converged at episode (fixed number of episodes reached) '+str(t))
                break
        # Stop if value converges
        elif stop_cond == 'q_red' and t%settings['Delta_T'] == 0 and t> 0:
            imp_prev = -(prev_R - av_R_noDR)/av_R_noDR # improvement after t - DeltaT
            imp_now = -(av_R_tmp - av_R_noDR)/av_R_noDR # improvement at t
            prev_R = av_R_tmp
            #stop if no improvements
            if abs(imp_now - imp_prev) < convergence_threshold: #(av_R_tmp < av_R_min) and 
                print('Converged at episode (fixed number of episodes reached) '+str(t))
                break
        
        # Evaluate system response to new action (p in t+T)

        agg_load, R_t, R_for_t, R_Nfor_t, dict_env, df_data = step(dict_env,df_data,df_data_save,max_price,t,runset,sysop,load,penalty,penalty_0,congestion_type,alpha,beta,gamma,delta)

        # Save for RL

        # Event corresponds to forecast
        R_for_list.pop(0)
        R_for_t = RL_design.normalize_R(R_for_t, df_baseline, t, df_data['event'].loc[t])
        df_data['Rewards_normalized'].loc[t] = R_for_t
        R_for_list += [R_for_t]
        # Event does not happen as forecasted
        R_Nfor_list.pop(0)
        R_Nfor_t = RL_design.normalize_R(R_Nfor_t, df_baseline, t, df_data['event'].loc[t])
        R_Nfor_list += [R_Nfor_t]
                
        # Next step

        # Determine next forecasted state
        s_t1_for, _, _ = RL_design.get_forecasted_state(df_data,t+1)

        # Compute reward in t
        expected_r = 0.
        for R_for, R_Nfor in zip(R_for_list, R_Nfor_list):
            expected_r += prob_for * R_for + (1. - prob_for) * R_Nfor
        expected_r = expected_r / len(R_for_list)  # average r

        # Save state - action - reward - state in buffer for time t
        buff.add(s_t_for, df_data['Price_f'].loc[t], expected_r, expected_r, s_t1_for, df_data['event_for'].loc[t], t)

        # Update actor and critic networks based on the buffer
        
        if (t >= WARM_UP):
            # Get batch of data
            batch = buff.getBatch(BATCH_SIZE)

            # Identify state, action, reward, next stae
            states_for = np.asarray([e[0] for e in batch]).reshape(np.asarray([e[0] for e in batch]).shape[0],state_dim)
            actions = np.asarray([e[1] for e in batch])
            rewards_for = np.asarray([e[2] for e in batch]) #rewards over past N periods
            y_t = np.ones((len(batch),1)) # Default values for value function
            new_states_for = np.asarray([e[4] for e in batch]).reshape(np.asarray([e[0] for e in batch]).shape[0],state_dim)
            
            # Calculate new Q_t+1 estimates
            target_q_values_for = critic.target_model.predict([new_states_for, actor.target_model.predict(new_states_for)])          #Prediction for t+1

            # Compute corrected values
            for k in range(len(batch)):
                # Get back to single y / no expectation because event not included anymore but continuous price
                y_t[k] = rewards_for[k] + GAMMA * target_q_values_for[k]

            # Train value function
            loss_t = critic.model.train_on_batch([states_for,actions], y=y_t) 
            loss[t] = loss_t

            # Use gradients to update policy function
            if True:
                relevant_inds = []
                for i in range(len(batch)):
                    if batch[i][-2] == 1:
                        relevant_inds += [i]
                states_for_events = states_for[relevant_inds, :]
                if states_for_events.shape[0] > 0:
                    a_for_grad = actor.model.predict(states_for_events)
                    grads = critic.gradients(states_for_events, a_for_grad)
                    actor.train(states_for_events, grads)
                    actor.target_train()

            # Retrain value function
            critic.target_train()
            
        # Move system to next (forecasted) state

        s_t_for = s_t1_for

    # Save training time
    time_train_end = time.time()

    # Wrap up learning process and save data
    
    # Save buffer
    df_history = buff.save_buffer(loss)
    df_history.to_csv(results+'/'+ind_code+'_df_buffer.csv')

    # Save intermediate evaluation of policy
    df_R_doc.to_csv(results+'/'+ind_code+'_R_doc.csv')
    
    # Save final optimal prices
    opt_prices = np.hstack((s_batch,actor.model.predict(s_batch)))
    df_optprices = pd.DataFrame(columns=state_cols+['opt_price'],data=opt_prices)
    df_optprices.to_csv(results+'/'+ind_code+'_opt_prices.csv')
    
    # Save models
    if settings['save_model'] == 1:
        save_model(results,ind_code,actor,critic)
    
    # Save training process
    df_data_training = df_data.copy()
    df_data = df_data.loc[0:]
    # Scale loads
    df_sol_el = alpha*dict_env['df_sol_el']
    df_sol_sto = beta*dict_env['df_sol_sto']
    df_sol_inter = gamma*dict_env['df_sol_inter']
    df_sol_shift = delta*dict_env['df_sol_shift']
    # Rename columns
    for col in df_sol_shift.columns:
        df_sol_shift.rename(columns={col:'Shift_'+col},inplace=True)
    for col in df_sol_inter.columns:
        df_sol_inter.rename(columns={col:'Inter_'+col},inplace=True)
    # Merge
    if (alpha) > 0.:
        df_data = df_data.merge(df_sol_el,left_index=True,right_index=True)
    if beta > 0:
        df_data = df_data.merge(df_sol_sto,left_index=True,right_index=True)
    if (gamma + delta) > 0.:
        df_data = df_data.merge(df_sol_inter,left_index=True,right_index=True)
        df_data = df_data.merge(df_sol_shift,left_index=True,right_index=True)
    # Save to csv
    df_data.to_csv(results+'/'+ind_code+'_df_data_RL.csv')
    
    """ Evaluate optimal variable price policy"""
    
    print('Evaluate optimal policy')

    time_eval_start = time.time()

    # Read out test file
    df_data = pd.read_csv('Input_Data/'+run+'_'+ind_code+'_test.csv',index_col=[0])
    df_data['Rewards'] = 0.0 #reset
    df_data['Price'] = 1.0  # reset
    df_data['Price_f'] = -1.0
    # Apply optimal variable price policy
    av_R_act, a, b, c, d, df_data, df_load = benchmarking.get_R_givenpolicy(df_data,df_data_save,runset,sysop,prob_for,actor,load,dict_load,congestion_type,penalty,penalty_0,settings,alpha,beta,gamma=gamma,delta=delta,no_periods=no_periods)
    # Save
    df_data = df_data.loc[:no_periods-1]
    df_data = df_data.merge(df_load,left_index=True,right_index=True)
    df_data.to_csv(results+'/'+ind_code+'_df_data_optpolicy.csv')
    time_eval_end = time.time()
    reduction_R = 100*(av_R_act-av_R_noDR)/av_R_noDR
    print('Optimal reward reduction (should be negative!): '+str(reduction_R))

    # Save time to produce computation time table in paper

    delta_t = time.time() - t0 # Time needed for learning + evaluation of variable price policy
    df_time = pd.DataFrame(index=['train_start','train_end','eval_start','eval_end'],columns=['time'],data=[time_train_start,time_train_end,time_eval_start,time_eval_end])
    df_time.to_csv(results+'/'+ind_code+'_df_time.csv')

    """ Benchmarking : Optimal ToU policy (ex post) """

    print('Benchmarking : ex post ToU')

    from benchmarking_ToU import grid_search
    grid_search(results,settings,run,scenario,ind)

    """ Benchmarking : ex ante ToU """

    print('Benchmarking : ex ante ToU')

    # Possible prices for ToU
    poss_prices = list(np.linspace(1.0,max_price,5))
    # Evaluate possible prices
    av_R_inner, a, b, c, d, df_data_inner, df_load_inner, p_inner_min = benchmarking.eval_ToUprice(results,run,ind_code,no_periods,av_R_noDR,poss_prices,runset,sysop,prob_for,load,dict_load,penalty,penalty_0, settings,alpha,beta,gamma,delta)

    """ Benchmarking : parametric policy"""

    print('Benchmarking : parametric policy')

    import online_paramopt_corr as param
    param.linear_opt(results, settings, run, scenario, ind)

    """ Evaluate welfare of everything"""

    print('Evaluate welfare of all approaches')

    from benchmarking_ToU import calculate_welfare
    calculate_welfare(results, results, settings, run, scenario, ind)
    
    """ Clean Up """

    print('Clean up temporary files and clear cache')
    K.backend.clear_session()
    import os
    os.remove(results+'/'+ind_code+'_df_data_tmp.csv')
    
    return reduction_R, t

# Wrapper to ensure that renaming of DDPG function does not cause problems
def SARSA(results,settings,run,scenario,ind):
    reduction_R, t = DDPG(results, settings, run, scenario, ind)
    return reduction_R, t

# Forwards the system by one time step : load operators take decisions, calculation of agg_load and reward
def step(dict_env,df_data,df_data_noDR,max_price,t,runset,sysop,load,penalty,penalty_0,congestion_type,alpha,beta,gamma,delta):
    # Get relevant probability matrix of customer expectations
    if load.exp == 'myopic':
        dict_env, sysop = process_design.get_probs_policy(df_data,dict_env['probs'],sysop,load,runset,t,dict_env) #Get past vec_flex from env, and next action specifically and not from data
    elif load.exp == 'perfect':
        # for instance (but not only) under ToU
        dict_env, sysop = process_design.get_probs_policy_perfect(df_data,dict_env['probs'],sysop,load,runset,t,dict_env) #Get past vec_flex from env, and next action specifically and not from data
    elif load.exp == 'ToU':
        # under ToU (only expect congestion during ToU period)
        dict_env, sysop = process_design.get_probs_policy_ToU(df_data, dict_env['probs'], sysop, load, runset, t,
                                                                  dict_env)  # Get past vec_flex from env, and next action specifically and not from data

    #Payment in current period (correct and == actual congestion for optimal SO)
    p_t = df_data['Price'].loc[t] #use real price, not featurized price
    p_ind_t = np.argwhere(p_t == sysop.p[:,0])[0][0]
    assert p_t == sysop.p[p_ind_t], sys.exit('Different prices in actual and ind notation')

    #Check for new day
    nextIsNewDay = ((t+1)%(sysop.period) == 0)
    
    """Dispatch decisions"""  
    agg_load = 0.0
    #Storage
    if beta > 0.:        
        V = stoO.update_storage_stoch(dict_env['Chsto'],dict_env['stos'],p_ind_t,sysop.p,dict_env['probs'],0,dict_env['shape0'],dict_env['shapeM'],dict_env['ineff_M_90'])
        dict_env['df_sol_sto'], dict_env['stos'] = stoO.get_optaction_sep(dict_env['stos'],V,dict_env['df_sol_sto'],p_t,t)
        agg_load += beta*dict_env['df_sol_sto'].loc[t].sum()
    
    #Interruptibles and Shiftables
    if (gamma + delta) > 0.:
        try:
            last_period = dict_env['lps'][dict_env['lps'][:,1]<(t+1),:][:,2].max()
        except:
            last_period = 0 #if no load is active yet
        #There are active loads at t -> optimization
        if last_period >= t:
            V = lpO.update_lp(dict_env['Ch'],dict_env['shapeC'],dict_env['lps'],p_ind_t,sysop.p,dict_env['probs'],t,t,last_period)
            dict_env['df_sol_inter'], dict_env['df_sol_shift'], dict_env['lps'] = lpO.get_optaction_sep(dict_env['lps'],dict_env['list_lp'],V,dict_env['df_sol_inter'],dict_env['df_sol_shift'],dict_env['list_lp'][0].repeat,p_t,t)
            agg_load += gamma*dict_env['df_sol_inter'].loc[t].sum() + delta*dict_env['df_sol_shift'].loc[t].sum()
        #No active loads during t -> no optimization
        if nextIsNewDay:
            dict_env['lps'][:,1] += dict_env['list_lp'][0].repeat
            dict_env['lps'][:,2] += dict_env['list_lp'][0].repeat
            dict_env['lps'][:,3] = 0

    #Elastic
    if alpha > 0.:
        if sysop.data: #el is connected to congestion data
            sys.exit('This needs to be corrected')
            dict_env['df_sol_el'].loc[t] = dict_env['els'][:,t-dict_env['df_data'].index[0],0]
        else: #el is independent of congestion data and needs to be scaled here
            tau = (t-df_data.index[0])%dict_env['els'].shape[1]

            # Price adjustment
            if (p_t - 1.0) > 0.0:  # reduction in load  #L_t, d_price, d_demand, eff_d_price (temp), L_net (temp)
                # effective price increase (if high price increase, take price increase where load drops to 0)
                dict_env['els'][:, tau, 3] = np.minimum(p_t, 1. + abs(max_price - 1.0) * dict_env['els'][:, tau, 1]) - 1.
                # calculate net load
                dict_env['els'][:, tau, 4] = (1. - dict_env['els'][:, tau, 3] / (1. + abs(max_price - 1.0)*dict_env['els'][:, tau,1] - 1.))*dict_env['els'][:, tau, 0]
            else:  # Increase in load
                # effective price decrease (if high price increase, take price increase where load drops to 0)
                dict_env['els'][:, tau, 3] = np.maximum(p_t,1. - abs(max_price - 1.0) * dict_env['els'][:, tau, 1]) - 1.
                # calculate net load
                dict_env['els'][:, tau, 4] = (1 + dict_env['els'][:, tau, 3] / (1. - abs(max_price - 1.0)*dict_env['els'][:, tau,1] - 1.)) * dict_env['els'][:, tau, 0]
            #
            dict_env['df_sol_el'].loc[t] = dict_env['els'][:,tau,4]
        agg_load += alpha*dict_env['df_sol_el'].loc[t].sum()

    """Total load and reward"""
    agg_load += df_data['inel_load'].loc[t]
    df_data.at[t,'agg_load'] = round(agg_load,3)

    """SO costs r"""
    df_data, R, R_alt = RL_design.determine_reward(sysop,t,df_data,df_data_noDR,penalty,penalty_0,p_t)
    if df_data['event'].loc[t] == df_data['event_for'].loc[t]:
        R_for = R
        R_Nfor = R_alt
    else:
        R_for = R_alt
        R_Nfor = R
    
    #Document data
    df_data.at[t,'r_t'] = R
    return agg_load, R, R_for, R_Nfor, dict_env, df_data

#Continuous exploration over the entire interval
#Continuous policy
#No noise if train_indicator = 0
def noise_cont_policy(model_obj,state_t,sysop,sigma,epsilon,train_indicator):
    #which featurized price is maximizing Q?
    p_opt_f = model_obj.model.predict(state_t)[0][0]
    theta = 0.15
    p_t_f_new = p_opt_f + train_indicator*epsilon*(theta*(0.0 - p_opt_f) + sigma*np.random.normal(0.0,1.0))
    p_t_f = np.round(min(max(p_t_f_new,-1.0),1.0),prec)
    return p_opt_f, p_t_f

# Save model if requested
def save_model(results,ind_code,actor,critic):
    actor.model.save(results+'/'+ind_code+'_actor.h5',overwrite=True,include_optimizer=True)
    actor.target_model.save(results+'/'+ind_code+'_actor_target.h5',overwrite=True,include_optimizer=True)
    critic.model.save(results+'/'+ind_code+'_critic.h5',overwrite=True,include_optimizer=True)
    critic.target_model.save(results+'/'+ind_code+'_critic_target.h5',overwrite=True,include_optimizer=True)
    return
