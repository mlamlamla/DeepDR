# Determines elastic load dispatch for given prices

import numpy as np
import pandas as pd

def get_env_dict(list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM, list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC, list_el, df_sol_el, els):
    dict_env = dict()
    dict_env['list_sto'] = list_sto
    dict_env['df_sol_sto'] = df_sol_sto
    dict_env['stos'] = stos
    dict_env['Chsto'] = Chsto
    dict_env['ineff_M_90'] = ineff_M_90
    dict_env['shape0'] = shape0
    dict_env['shapeM'] = shapeM
    dict_env['list_lp'] = list_lp
    dict_env['df_sol_inter'] = df_sol_inter
    dict_env['df_sol_shift'] = df_sol_shift
    dict_env['lps'] = lps
    dict_env['Ch'] = Ch
    dict_env['shapeC'] = shapeC
    dict_env['list_el'] = list_el
    dict_env['df_sol_el'] = df_sol_el
    dict_env['els'] = els
    return dict_env

def initialize_el(dict_load, df_data, runset, loads_sep, sysop):
    list_el = dict_load['list_el']
    h0 = int(df_data.index[0])
    if loads_sep:
        cols = [str(l.load_ID) + '_' + str(l.d_price)+'_'+str(l.d_demand) for l in list_el]
        df_sol_el = pd.DataFrame(index=range(h0, h0+len(df_data)-runset.mpc+1),columns=cols,data=0.0)  # Only saves realized states and decisions
    #All load responses together, important for RL
    else:
        df_sol_el = pd.DataFrame(index=range(h0, h0+len(df_data)-runset.mpc+1),columns=['L','u','x','min_costs'],data=0.0)  # Only saves realized states and decisions 
    if len(list_el) > 0:
        els = get_els(list_el,df_data,sysop)
    else:
        els = np.nan
    return list_el, df_sol_el, els

#Saves load and d_price and d_demand to enable online calculation of elastic DR
def get_els(list_el,df_data,sysop):
    #3D: el, t, p
    if sysop.data:
        len_df = len(df_data)
    else:
        len_df = len(list_el[0].df_profile)
    els_sep = np.zeros([len(list_el),len_df,5]) #L_t, d_price, d_demand, eff_d_price (temp), L_net (temp)
    for el in list_el:
        els = np.zeros([len_df,5]) #L_t, d_price, d_demand, eff_d_price (temp), L_net (temp)
        if sysop.data:
            temp_df = df_data.join(pd.DataFrame(index=el.df_profile.index,data=el.df_profile['Load']))
        else:
            temp_df= pd.DataFrame(index=el.df_profile.index,data=el.df_profile['Load'])
        els[:,0] = temp_df['Load']
        els[:,1] = el.d_price
        els[:,2] = el.d_demand   
        els_sep[list_el.index(el),:,:] = els
    return els_sep