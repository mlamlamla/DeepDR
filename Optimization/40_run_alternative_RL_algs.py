# Runs Deep DR with alternative Deep RL algorithms
# This requires another venv than 10_main.py (see requirements_stablebaseline.txt)

# Import standard Python libraries
import os
import numpy as np
import pandas as pd
import sys

# Import stablebaselines3 requirements
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3 import DDPG, TD3, SAC
from stable_baselines3 import A2C
import torch as th

# Parametrization
start = int(sys.argv[1])
end = int(sys.argv[2])

# Which parametrization/scenario of 10_main.py to re-run with other Deep RL algorithms
ind = 0
run = 'paper_240630_AugHighSto'

# Paths
input_path = 'Input_Data/'
result_path = 'Results_' + run + '/'
logdir = result_path

# Settings file
df_settings_RL = pd.read_csv(input_path + 'df_settings_RL_240630_AugHighSto_rnd.csv',index_col=[0])

# Start re-optimization
for ID in df_settings_RL.index[start:(end+1)]:
    for sc in range(20):
        # Which run
        print(str(sc).zfill(2) + '_' + str(ind).zfill(4))
        print(ID)

        # Define options for next environment: paths, filename etc.
        options = {'which':'training',
                       'run':run,
                       'input_path':input_path,
                       'results_path':result_path,
                       'ind_code':str(sc).zfill(2) + '_' + str(ind).zfill(4),
                       'algorithm':df_settings_RL['algorithm'].loc[ID],
                       'name':str(ID).zfill(3)
                      }
        print(options)

        try:
            # Number of steps
            training_steps = df_settings_RL['training_steps'].loc[ID]
            evaluation_steps = df_settings_RL['evaluation_steps'].loc[ID]

            # Set environment for training
            env = gym.make("DeepDR",max_episode_steps=training_steps)
            env.reset(options=options)

            # Set optimizer arguments
            optimizer_kwargs = dict()
            if not np.isnan(df_settings_RL['eps'].loc[ID]):
                optimizer_kwargs['eps'] = float(df_settings_RL['eps'].loc[ID])
            if not np.isnan(df_settings_RL['weight_decay'].loc[ID]):
                optimizer_kwargs['weight_decay'] = float(df_settings_RL['weight_decay'].loc[ID])

            # Set policy arguments
            policy_kwargs = dict()
            try:
                policy_kwargs['net_arch'] = dict(pi=[int(i) for i in df_settings_RL['NN_a'].loc[ID].split(',')], qf=[int(i) for i in df_settings_RL['NN_c'].loc[ID].split(',')])
            except:
                print('Could not assign network: ' + str(df_settings_RL['NN_a'].loc[ID]) + ' and ' + str(df_settings_RL['NN_c'].loc[ID]))
                pass
            try:
                if df_settings_RL['activation_fn'].loc[ID] == 'ReLU':
                    policy_kwargs['activation_fn'] = th.nn.ReLU # implement multiple ones
                else:
                    print('No valid activation fct assigned: ' + str(df_settings_RL['activation_fn'].loc[ID]))
            except:
                print('No valid activation fct assigned: ' + str(df_settings_RL['activation_fn'].loc[ID]))
                pass
            if not np.isnan(df_settings_RL['n_critics'].loc[ID]): # only for DDPG?
               policy_kwargs['n_critics'] = int(df_settings_RL['n_critics'].loc[ID])
            # Non-Adam optimizers also have alpha etc.
            policy_kwargs['optimizer_kwargs'] = optimizer_kwargs

            # Set algorithm arguments
            algorithm_arguments = {}
            if not np.isnan(df_settings_RL['learning_starts'].loc[ID]):
                algorithm_arguments['learning_starts'] = int(df_settings_RL['learning_starts'].loc[ID])
            if not np.isnan(df_settings_RL['batch_size'].loc[ID]):
                algorithm_arguments['batch_size'] = int(df_settings_RL['batch_size'].loc[ID])
            if not np.isnan(df_settings_RL['gamma'].loc[ID]): 
                algorithm_arguments['gamma'] = float(df_settings_RL['gamma'].loc[ID])
            if not np.isnan(df_settings_RL['gae_lambda'].loc[ID]):
                algorithm_arguments['gae_lambda'] = float(df_settings_RL['gae_lambda'].loc[ID])
            if not np.isnan(df_settings_RL['tau'].loc[ID]):
                algorithm_arguments['tau'] = float(df_settings_RL['tau'].loc[ID])
            if not np.isnan(df_settings_RL['train_freq'].loc[ID]): # only for DDPG?
                algorithm_arguments['train_freq'] = int(df_settings_RL['train_freq'].loc[ID])
            if not np.isnan(df_settings_RL['policy_delay'].loc[ID]):
                algorithm_arguments['policy_delay'] = int(df_settings_RL['policy_delay'].loc[ID])
            if not np.isnan(df_settings_RL['target_policy_noise'].loc[ID]):
                algorithm_arguments['target_policy_noise'] = float(df_settings_RL['target_policy_noise'].loc[ID])
            if not np.isnan(df_settings_RL['target_noise_clip'].loc[ID]): # only for DDPG?
                algorithm_arguments['target_noise_clip'] = float(df_settings_RL['target_noise_clip'].loc[ID])
            if not np.isnan(df_settings_RL['clip_range'].loc[ID]):
                algorithm_arguments['clip_range'] = float(df_settings_RL['clip_range'].loc[ID])
            if not np.isnan(df_settings_RL['clip_range_vf'].loc[ID]):
                algorithm_arguments['clip_range_vf'] = int(df_settings_RL['clip_range_vf'].loc[ID]) # Default is None
            if not np.isnan(df_settings_RL['cg_max_steps'].loc[ID]): 
                algorithm_arguments['cg_max_steps'] = int(df_settings_RL['cg_max_steps'].loc[ID])
            if not np.isnan(df_settings_RL['cg_damping'].loc[ID]):
                algorithm_arguments['cg_damping'] = float(df_settings_RL['cg_damping'].loc[ID])
            if not np.isnan(df_settings_RL['line_search_shrinking_factor'].loc[ID]):
                algorithm_arguments['line_search_shrinking_factor'] = float(df_settings_RL['line_search_shrinking_factor'].loc[ID])
            if not np.isnan(df_settings_RL['line_search_max_iter'].loc[ID]): # only for DDPG?
                algorithm_arguments['line_search_max_iter'] = int(df_settings_RL['line_search_max_iter'].loc[ID])
            if not np.isnan(df_settings_RL['n_critic_updates'].loc[ID]):
                algorithm_arguments['n_critic_updates'] = int(df_settings_RL['n_critic_updates'].loc[ID])
            if not np.isnan(df_settings_RL['target_kl'].loc[ID]):
                algorithm_arguments['target_kl'] = float(df_settings_RL['target_kl'].loc[ID])
            if not np.isnan(df_settings_RL['sub_sampling_factor'].loc[ID]): # only for DDPG?
                algorithm_arguments['sub_sampling_factor'] = int(df_settings_RL['sub_sampling_factor'].loc[ID])
            if not np.isnan(df_settings_RL['gradient_steps'].loc[ID]): 
                algorithm_arguments['gradient_steps'] = int(df_settings_RL['gradient_steps'].loc[ID])
            if not np.isnan(df_settings_RL['target_update_interval'].loc[ID]):
                algorithm_arguments['target_update_interval'] = int(df_settings_RL['target_update_interval'].loc[ID])
            if isinstance(df_settings_RL['target_entropy'].loc[ID],str):
                algorithm_arguments['target_entropy'] = (df_settings_RL['target_entropy'].loc[ID])
            elif isinstance(df_settings_RL['target_entropy'].loc[ID],float):
                if not np.isnan(df_settings_RL['target_entropy'].loc[ID]):
                    algorithm_arguments['target_entropy'] = float(df_settings_RL['target_entropy'].loc[ID]) # default: 'auto'
            if not np.isnan(df_settings_RL['top_quantiles_to_drop_per_net'].loc[ID]): # only for DDPG?
                algorithm_arguments['top_quantiles_to_drop_per_net'] = int(df_settings_RL['top_quantiles_to_drop_per_net'].loc[ID])
            if not np.isnan(df_settings_RL['n_critic_updates'].loc[ID]):
                algorithm_arguments['n_critic_updates'] = int(df_settings_RL['n_critic_updates'].loc[ID])
            if not np.isnan(df_settings_RL['target_kl'].loc[ID]):
                algorithm_arguments['target_kl'] = float(df_settings_RL['target_kl'].loc[ID])
            if isinstance(df_settings_RL['normalize_advantage'].loc[ID],bool):
                algorithm_arguments['normalize_advantage'] = (df_settings_RL['normalize_advantage'].loc[ID]) # else none
            if isinstance(df_settings_RL['ent_coef'].loc[ID],float):
                if not np.isnan(df_settings_RL['ent_coef'].loc[ID]): 
                    algorithm_arguments['ent_coef'] = float(df_settings_RL['ent_coef'].loc[ID])
            elif isinstance(df_settings_RL['ent_coef'].loc[ID],float):
                algorithm_arguments['ent_coef'] = (df_settings_RL['ent_coef'].loc[ID])
            if not np.isnan(df_settings_RL['vf_coef'].loc[ID]):
                algorithm_arguments['vf_coef'] = float(df_settings_RL['vf_coef'].loc[ID])
            if not np.isnan(df_settings_RL['max_grad_norm'].loc[ID]):
                algorithm_arguments['max_grad_norm'] = float(df_settings_RL['max_grad_norm'].loc[ID])
            if not np.isnan(df_settings_RL['rms_prop_eps'].loc[ID]):
                algorithm_arguments['rms_prop_eps'] = float(df_settings_RL['rms_prop_eps'].loc[ID])
            if isinstance(df_settings_RL['use_rms_prop'].loc[ID],bool):
                algorithm_arguments['use_rms_prop'] = (df_settings_RL['use_rms_prop'].loc[ID])
            if isinstance(df_settings_RL['use_sde'].loc[ID],bool):
                algorithm_arguments['use_sde'] = (df_settings_RL['use_sde'].loc[ID])
            if not np.isnan(df_settings_RL['sde_sample_freq'].loc[ID]):
                algorithm_arguments['sde_sample_freq'] = int(df_settings_RL['sde_sample_freq'].loc[ID])
            if isinstance(df_settings_RL['use_sde_at_warmup'].loc[ID],bool):
                algorithm_arguments['use_sde_at_warmup'] = (df_settings_RL['use_sde_at_warmup'].loc[ID])

            # Policy
            if str(df_settings_RL['action_noise'].loc[ID]) == 'OrnsteinUhlenbeck':
                n_actions = env.action_space.shape[-1]
                param_noise = None
                algorithm_arguments['action_noise'] = OrnsteinUhlenbeckActionNoise(mean=np.zeros(n_actions), sigma=float(df_settings_RL['sigma'].loc[ID]) * np.ones(n_actions))
            else:
                print('no such action type: ' + str(df_settings_RL['action_noise'].loc[ID]))

            print(algorithm_arguments)
            # import pdb; pdb.set_trace()
            # A2C
            if df_settings_RL['algorithm'].loc[ID] == 'A2C':
                model = A2C(df_settings_RL['policy'].loc[ID], env, n_steps=training_steps, verbose=1,
                    **algorithm_arguments,
                    policy_kwargs = policy_kwargs
                )
            # PPO
            elif df_settings_RL['algorithm'].loc[ID] == 'PPO':
                model = PPO(df_settings_RL['policy'].loc[ID], env, n_steps=training_steps, verbose=1,
                    **algorithm_arguments,
                    policy_kwargs = policy_kwargs
                )
            # TRPO
            elif df_settings_RL['algorithm'].loc[ID] == 'TRPO':
                model = TRPO(df_settings_RL['policy'].loc[ID], env, n_steps=int(training_steps), verbose=1,
                    **algorithm_arguments,
                    policy_kwargs = policy_kwargs
                    )
            # DDPG
            elif df_settings_RL['algorithm'].loc[ID] == 'DDPG':
                model = DDPG('MlpPolicy',
                    env, 
                    **algorithm_arguments,
                    policy_kwargs = policy_kwargs,
                    verbose = 0,
                    seed= None,
                    device = "auto",
                    _init_setup_model = True)
            # TD3
            elif df_settings_RL['algorithm'].loc[ID] == 'TD3':
                model = TD3(df_settings_RL['policy'].loc[ID], env, verbose=1,
                    **algorithm_arguments,
                    policy_kwargs = policy_kwargs,
                    seed= None,
                    device = "auto",
                    _init_setup_model = True)
            # SAC
            elif df_settings_RL['algorithm'].loc[ID] == 'SAC':
                model = SAC(df_settings_RL['policy'].loc[ID], env, 
                    **algorithm_arguments,
                    policy_kwargs = policy_kwargs,
                    verbose = 0,
                    seed= None,
                    device = "auto",
                    _init_setup_model = True)
            # TQC
            elif df_settings_RL['algorithm'].loc[ID] == 'TQC':
                model = TQC(df_settings_RL['policy'].loc[ID], env, verbose=1,
                    **algorithm_arguments,
                    seed= None,
                    device = "auto",
                    _init_setup_model = True)
            
            else:
                import sys; sys.exit(df_settings_RL['algorithm'].loc[ID] + ' is not implemented')

            # Train agent(s)
            model.learn(total_timesteps=training_steps,progress_bar=False)

            # Evaluate the trained agent
            eval_env = gym.make("DeepDR")
            options['which'] = 'test'
            eval_env.reset(options=options)
            mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=1, n_eval_steps=evaluation_steps)
            print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")

        except:
            print('Not successful')
