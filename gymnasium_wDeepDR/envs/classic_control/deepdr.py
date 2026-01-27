__credits__ = ["ML Arlt"]

import math
from typing import TYPE_CHECKING, List, Optional

import numpy as np
import pandas as pd
import sys
import time
import math

import gymnasium as gym
from gymnasium import error, spaces
from gymnasium.error import DependencyNotInstalled
from gymnasium.utils import EzPickle

from Classes.load import Load
from Classes.sysop import SysOp
from Classes.runset import RunSet
from el_optimization import initialize_el, get_env_dict
import sto_optimization as stoO
import lp_optimization as lpO

import tools as tools
import RL_design
import process_design
from process_design import ToU, ToU_start, ToU_end
import benchmarking

# State definition
no_forward_periods = 0 #3 #0 # number of prev retail prices to include for full reward calculation and state update
no_forward_WSperiods = 0  # 3 #0 # number of prev WS prices to include for full reward calculation and state update
state_cols = ['sin', 'cos', 'price_WS_for_t']  # for saving opt policies later on

class DeepDR(gym.Env):
    """
    ## Description
    This is a distribution system with flexible loads which respond to prices.

    ## Action Space
    Actions are prices.

    ## Observation Space
    Aggregate load

    ## Rewards
    Time-specific social welfare (= WS procurement cost, consumer surplus, congestion costs)

    ## Starting State
    Flat prices, no price deviations and inter-temporal optimization

    ## Episode Termination
    The episode will terminate after the given number of steps.

    ## Arguments (OPEN)
    To use to the _hardcore_ environment, you need to specify the
    `hardcore=True` argument like below:
    ```python
    import gymnasium as gym
    env = gym.make("BipedalWalker-v3", hardcore=True)
    ```

    ## Version History
    - v0: Initial version


    <!-- ## References -->

    ## Credits
    Created by ML Arlt

    """

    # metadata = {
    #     "render_modes": ["human", "rgb_array"],
    #     "render_fps": FPS,
    # }


    def __init__(self, render_mode: Optional[str] = None):

        self.df_data = None

        # Specify run
        self.input_path = None
        self.results_path = None
        self.ind_code = None
        self.filename = None
        self.algorithm = None

        self.run = None
        self.name = str(time.time()).split('.')[0]

        # Initialize parameters
        self.runset = None
        self.dict_load = None
        self.alpha = None
        self.beta = None
        self.gamma = None
        self.delta = None
        self.df_data_noDR = None
        self.max_price = None
        self.sysop = None
        self.penalty = None
        self.penalty_0 = None

        # This is the normalized price
        self.action_space = spaces.Box(-1.0, 1.0, dtype=np.float32)

        # This is the state: hour and WS price - needs to be aligned with state definition in step()
        self.observation_space = spaces.Box(low=np.array([-1.0, -1.0, 1.0]), high=np.array([1.0, 1.0, 5.0]), dtype=np.float32)
        self.state = None # Current state at t, as forecasted in t-sysop.T
        self.state_t1 = None # State at (t+1), as forecasted in t-sysop.T+1

        self.onpolicy_steps = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = {'which':'test','run':None,'input_path':None,'results_path':None,'ind_code':None,'algorithm':None,'name':None},
    ):
        super().reset(seed=seed)
        # Note that if you use custom reset bounds, it may lead to out-of-bound
        # state/observations.

        # Test that all specifications are set
        try:
            self.input_path = options['input_path']
            self.run = options['run']
            self.results_path  = options['results_path']
            self.ind_code  = options['ind_code']
            self.algorithm  = options['algorithm']
            self.name = options['name']
            self.which = options['which']
            self.options = {'which':options['which'], # included by MLA
                    'run':options['run'],
                    'input_path':options['input_path'],
                    'results_path':options['results_path'],
                    'ind_code':options['ind_code'],
                    'algorithm':options['algorithm'],
                    'name':options['name']
                    }
        except:
            print('options already set to environment: '+self.input_path)

        if (self.input_path is None) or (self.input_path is None) or (self.input_path is None) or (self.input_path is None):
            import sys; sys.exit('Specifying parameters missing')
            #import pdb; pdb.set_trace()

        # Unpack settings
        df_settings = pd.read_csv(self.input_path + self.run + '.csv', dtype={'Load_ID': str}, index_col=[0])
        settings = df_settings.loc[int(self.ind_code.split('_')[1])]

        # Build distribution system
        self.runset = RunSet(mpc=24, folder=self.results_path, use_olddir=True, rpl_files=True)
        congestion_type = 'L' # load reduction only
        C_share = settings['C_share'] # if C_share = 999, wholesale market scenario/no congestion
        min_price = 1.0
        prob_for = settings['prob_correctevent'] #forecasting quality
        self.sysop = SysOp(data=None, p=np.ones((1, 0)), T=int(settings['T']), exp=settings['SO_exp'], period=24,
                      DRtype='L', min_price=min_price, max_price=self.max_price) # hard-coded L for load reduction

        # Build load portfolio
        self.dict_load = tools.list_flextypes(self.input_path + settings['flex_file'])
        self.load = Load(ID=settings['Load_ID'], exp=settings['exp'], prob=settings['Load_prob']) #'00' flexibly adapts a zero load profile to SysOp data
        inel_share = settings['inel_share']

        # Newly initialize loads
        try:
            df_data = pd.read_csv('Input_Data/' + self.run + '_' + self.ind_code + '_test.csv',index_col=[0])
        except:
            import sys; sys.exit('Input_Data/' + self.run + '_' + self.ind_code + '_test.csv not found')
        df_data['event_for'] = 0 # No price changes allowed
        df_data['Price'] = 1.
        df_data['Price_f'] = -1.0
        dict_load = tools.list_flextypes('Input_Data/'+settings['flex_file'])
        list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM = stoO.initialize_sto(
            dict_load, df_data, self.runset, True)
        list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC = lpO.initialize_lp(
            dict_load, df_data, self.runset, True)
        list_el, df_sol_el, els = initialize_el(
            dict_load, df_data, self.runset, True, self.sysop)
        dict_env = get_env_dict(list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM,
                                list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC, list_el, df_sol_el, els)
        dict_env['probs'] = np.ones(
            (self.runset.mpc, self.sysop.p.shape[0], self.sysop.p.shape[0]))
        alpha, beta, gamma, delta = benchmarking.calculate_loadshares(settings, list_el, els, list_sto, stos, list_lp)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

        # Derive reward baseline for stable learning
        try:
            df_data_noDR_baseline = pd.read_csv(self.results_path + self.ind_code + '_df_data_noDR.csv',index_col=[0])
        except:
            import sys; sys.exit(self.results_path + self.ind_code + '_df_data_noDR.csv not found')
        df_baseline = RL_design.determine_baseline(df_data_noDR_baseline)
        self.df_data_noDR = df_data_noDR_baseline
        
        # Characteristics of DR policy
        # min_price = 1.0
        try:
            df_data_max = pd.read_csv(self.input_path + self.run + '_' + self.ind_code + '_test.csv', index_col=[0])
        except:
            import sys; sys.exit(self.input_path + self.run + '_' + self.ind_code + '_test.csv not found')
        self.max_price = df_data_max['price_WS_for'].max()
        
        # Adjust observation space
        self.observation_space = spaces.Box(low=np.array([-1.0, -1.0, 1.0]), high=np.array([1.0, 1.0, self.max_price]), dtype=np.float32)

        # Other optimization-related variables
        self.penalty = settings['penalty']  # penalty if exceeding threshold
        self.penalty_0 = settings['penalty_0']

        # File name used for saving
        self.filename = self.results_path + self.ind_code + '_' + options['which'] + '_' + self.algorithm + '_' + self.name
        print(self.filename)

        # Load training or test data: for load initialization, identification of first state, learning, or evaluation
        if options['which'] == 'test':
            self.df_data = pd.read_csv(self.input_path + self.run + '_' + self.ind_code + '_test.csv',index_col=[0]) # initialize_sto works because len(df_test) == len(df_training)
        elif options['which'] == 'training':
            try:
                self.df_data = pd.read_csv(self.input_path + self.run + '_' + self.ind_code + '_training.csv',index_col=[0]) # initialize_sto works because len(df_test) == len(df_training)
            except:
                import sys; sys.exit(self.input_path + self.run + '_' + self.ind_code + '_training.csv not found')

        # Include columns which are later required
        self.df_data['Price'] = 1.0
        self.df_data['Price_f'] = -1.
        self.df_data['agg_load'] = np.nan
        self.df_data['r_t'] = np.nan
        self.df_data['R_proc'] = np.nan
        self.df_data['R_cong'] = np.nan
        self.df_data['R_CS'] = np.nan
        self.df_data['Rewards'] = np.nan
        self.df_data['Rewards_normalized'] = np.nan

        # Reset loads
        list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM = stoO.initialize_sto(self.dict_load, self.df_data, self.runset, True)
        list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC = lpO.initialize_lp(self.dict_load, self.df_data, self.runset, True)
        list_el, df_sol_el, els = initialize_el(self.dict_load, self.df_data, self.runset, True, self.sysop)
        dict_env = get_env_dict(list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM, list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC, list_el, df_sol_el, els)
        dict_env['probs'] = np.ones((self.runset.mpc,self.sysop.p.shape[0],self.sysop.p.shape[0])) #only price 1 in the beginning
        self.dict_env = dict_env

        # Compute first state (as forecasted t-sysop.T before)

        t = 0 # at reset
        np_state_for = np.array((np.sin(t*2*np.pi/24),np.cos(t*2*np.pi/24)))
        for dt in range(no_forward_periods):
            np_price = np.array((self.df_data['Price_f'].loc[t - no_forward_periods + dt]))
            np_state_for = np.hstack((np_state_for,np_price))
        for dt in range(no_forward_WSperiods):
            np_price = np.array((self.df_data['price_WS_for'].loc[t - no_forward_WSperiods + dt]))
            np_state_for = np.hstack((np_state_for,np_price))
        norm_WS_price = RL_design.pt_to_pf(self.df_data['price_WS_for'].loc[t])
        np_cong_for = np.array((norm_WS_price))  # that's relevant for policy choice
        np_state_for = np.hstack((np_state_for,np_cong_for)).reshape(1, len(state_cols))

        self.state = np_state_for

        # Reset steps
        self.onpolicy_steps = 0

        return np.array(self.state, dtype=np.float32), {}

    def step(self, action):
        # Gets action t+T
        assert self.action_space.contains(
            action
        ), f"{action!r} ({type(action)}) invalid"
        assert self.state is not None, "Call reset before using step method."

        # Get current timestep t
        t = self.onpolicy_steps

        # Compute state t+1
        np_state_for1 = np.array((np.sin((t+1)*2*np.pi/24),np.cos((t+1)*2*np.pi/24)))
        for dt in range(no_forward_periods):
            np_price1 = np.array((self.df_data['Price_f'].loc[(t+1) - no_forward_periods + dt]))
            np_state_for1 = np.hstack((np_state_for1,np_price1))
        for dt in range(no_forward_WSperiods):
            np_price1 = np.array((self.df_data['price_WS_for'].loc[(t+1) - no_forward_WSperiods + dt]))
            np_state_for1 = np.hstack((np_state_for1,np_price1))

        # Get action
        norm_WS_price1 = RL_design.pt_to_pf(self.df_data['price_WS_for'].loc[(t+1)])
        np_cong_for1 = np.array((norm_WS_price1))  # that's relevant for policy choice
        np_state_for1 = np.hstack((np_state_for1,np_cong_for1)).reshape(1, len(state_cols))
        self.state_t1 = np_state_for1

        # Set price
        self.df_data.at[t+self.sysop.T,'Price'] = RL_design.pf_to_pt(action) # price
        self.df_data.at[t+self.sysop.T,'Price_f'] = action

        # Compute load expectations
        if self.load.exp == 'myopic':
            self.dict_env, self.sysop = process_design.get_probs_policy(self.df_data,self.dict_env['probs'],self.sysop,self.load,self.runset,t,self.dict_env) #Get past vec_flex from env, and next action specifically and not from data
        elif self.load.exp == 'perfect':
            # for instance (but not only) under ToU
            self.dict_env, self.sysop = process_design.get_probs_policy_perfect(self.df_data,self.dict_env['probs'],self.sysop,self.load,self.runset,t,self.dict_env) #Get past vec_flex from env, and next action specifically and not from data
        elif self.load.exp == 'ToU':
            # under ToU (only expect congestion during ToU period)
            self.dict_env, self.sysop = process_design.get_probs_policy_ToU(self.df_data, self.dict_env['probs'], self.sysop, self.load, self.runset, t,
                                                                      self.dict_env)  # Get past vec_flex from env, and next action specifically and not from data
        # Get price at t
        # This is the action at time t which also needs to be saved to buffer
        p_t = self.df_data['Price'].loc[t] #use real price, not featurized price
        p_ind_t = np.argwhere(p_t == self.sysop.p[:,0])[0][0]
        assert p_t == self.sysop.p[p_ind_t], sys.exit('Different prices in actual and ind notation')

        #Check for new day
        nextIsNewDay = ((t+1)%(self.sysop.period) == 0)
        
        """Dispatch decisions"""  
        agg_load = 0.0
        #Storage
        if self.beta > 0.:        
            V = stoO.update_storage_stoch(self.dict_env['Chsto'],self.dict_env['stos'],p_ind_t,self.sysop.p,self.dict_env['probs'],0,self.dict_env['shape0'],self.dict_env['shapeM'],self.dict_env['ineff_M_90'])
            self.dict_env['df_sol_sto'], self.dict_env['stos'] = stoO.get_optaction_sep(self.dict_env['stos'],V,self.dict_env['df_sol_sto'],p_t,t)
            agg_load += self.beta*self.dict_env['df_sol_sto'].loc[t].sum()
        
        #Interruptibles and Shiftables
        if (self.gamma + self.delta) > 0.:
            try:
                last_period = self.dict_env['lps'][self.dict_env['lps'][:,1]<(t+1),:][:,2].max()
            except:
                last_period = 0 #if no load is active yet
            #There are active loads at t -> optimization
            if last_period >= t:
                V = lpO.update_lp(self.dict_env['Ch'],self.dict_env['shapeC'],self.dict_env['lps'],p_ind_t,self.sysop.p,self.dict_env['probs'],t,t,last_period)
                self.dict_env['df_sol_inter'], self.dict_env['df_sol_shift'], self.dict_env['lps'] = lpO.get_optaction_sep(self.dict_env['lps'],self.dict_env['list_lp'],V,self.dict_env['df_sol_inter'],self.dict_env['df_sol_shift'],self.dict_env['list_lp'][0].repeat,p_t,t)
                agg_load += self.gamma*self.dict_env['df_sol_inter'].loc[t].sum() + self.delta*self.dict_env['df_sol_shift'].loc[t].sum()
            #No active loads during t -> no optimization
            if nextIsNewDay:
                self.dict_env['lps'][:,1] += self.dict_env['list_lp'][0].repeat
                self.dict_env['lps'][:,2] += self.dict_env['list_lp'][0].repeat
                self.dict_env['lps'][:,3] = 0

        #Elastic
        if self.alpha > 0.:
            if self.sysop.data: #el is connected to congestion data
                sys.exit('This needs to be corrected')
                self.dict_env['df_sol_el'].loc[t] = self.dict_env['els'][:,t-self.dict_env['df_data'].index[0],0]
            else: #el is independent of congestion data and needs to be scaled here
                tau = (t-self.df_data.index[0])%self.dict_env['els'].shape[1]

                # Price adjustment
                if (p_t - 1.0) > 0.0:  # reduction in load  #L_t, d_price, d_demand, eff_d_price (temp), L_net (temp)
                    # effective price increase (if high price increase, take price increase where load drops to 0)
                    self.dict_env['els'][:, tau, 3] = np.minimum(p_t, 1. + abs(self.max_price - 1.0) * self.dict_env['els'][:, tau, 1]) - 1.
                    # calculate net load
                    self.dict_env['els'][:, tau, 4] = (1. - self.dict_env['els'][:, tau, 3] / (1. + abs(self.max_price - 1.0)*self.dict_env['els'][:, tau,1] - 1.))*self.dict_env['els'][:, tau, 0]
                else:  # Increase in load
                    # effective price decrease (if high price increase, take price increase where load drops to 0)
                    self.dict_env['els'][:, tau, 3] = np.maximum(p_t,1. - abs(self.max_price - 1.0) * self.dict_env['els'][:, tau, 1]) - 1.
                    # calculate net load
                    self.dict_env['els'][:, tau, 4] = (1 + self.dict_env['els'][:, tau, 3] / (1. - abs(self.max_price - 1.0)*self.dict_env['els'][:, tau,1] - 1.)) * self.dict_env['els'][:, tau, 0]
                #
                self.dict_env['df_sol_el'].loc[t] = self.dict_env['els'][:,tau,4]
            agg_load += self.alpha*self.dict_env['df_sol_el'].loc[t].sum()

        """Total load and reward at time t"""
        agg_load += self.df_data['inel_load'].loc[t]
        self.df_data.at[t,'agg_load'] = round(agg_load,3)
        self.df_data, reward, R_alt = RL_design.determine_reward(self.sysop,t,self.df_data,self.df_data_noDR,self.penalty,self.penalty_0,p_t)
        self.df_data.at[t,'r_t'] = reward

        # Update state
        self.state = self.state_t1
        self.state_t1 = None

        # Save data
        log_file = self.filename +'.txt'
        cols = ['time','price_WS','price_WS_for','event','event_for','Price', 'Price_f', 'agg_load', 'r_t', 'R_proc', 'R_cong', 'R_CS', 'Rewards', 'Rewards_normalized']
        if self.onpolicy_steps == 0:
            list_results_str = ''
            for lr in cols:
                list_results_str += str(lr) + ';'
            with open(log_file, 'a') as the_file:
                the_file.write(list_results_str[:-1]  + '\n')
        # import pdb; pdb.set_trace()
        list_results = self.df_data[cols].loc[self.onpolicy_steps].to_list()
        list_results_str = ''
        for lr in list_results:
            list_results_str += str(lr) + ';'
        with open(log_file, 'a') as the_file:
            the_file.write(list_results_str[:-1]  + '\n')

        # Update steps
        self.onpolicy_steps += 1
        if self.onpolicy_steps > 100000:
            terminated = True
        else:
            terminated = False

        if self.render_mode == "human":
            self.render()

        # This returns the next state t+1
        return np.array(self.state, dtype=np.float32), reward, terminated, False, {}

    def render(self):
        return

    def close(self):
        return
