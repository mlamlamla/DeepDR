# Optimization

## Automated preparation

* **00_fetch_data.py**: Downloads CAISO data (system demand and RTP)
* **01_create_loadportfolios.ipynb**: Create flexible load potfolio based on CAISO data

## Manual preparation

* Prepare settings file for Deep DR runs and save to Input_Data: 'paper_' + run + '.csv'
* Prepare settings file for DR function runs and save to Input_Data: 'paper_' + run + '_DR.csv'
* Prepare settings file for alternative DeepDR approaches to Input_Data: 'df_settings_RL_' + run + '_rnd.csv'

## Simulation

* **10_main.py**: Reads Deep DR settings file and runs Deep DR and all benchmarks (requirements: requirements_DeepDR.txt)
  - Run by python3 10_main.py start_ind end_ind
* **20_DR_fixed.py**: Read DR function settings file and simulates flexible load behavior in response to given prices
* **30_recompile_results.py**: Collects all results (input to evaluation file)
* **40_run_alternative_RL_algs.py**: Reads alternative RL settings file and runs  alternative Deep DR algorithms (requirements: requirements_stablebaseline.txt; modified gymnasium package, as posted in root folder of this repository)
* **50_recompile_results_alternative_RL_algs.py**: Collects all results (input to evaluation file)

## Evaluation

* **60_Fig1_DR_program_WSprice.drawio**: Figure 1
* **61_Figures_and_tables.ipynb**: Plots all figures and compiles all tables