# -*- coding: utf-8 -*-
"""
Defines the dynamic programming for cost optimization

Costs are defined positively
Cost matrix ordering:
    - discharge / nothing / charge
    - within actions according to storage id
"""
#Import packages
import time
import sys
import numpy as np
import pandas as pd
np.set_printoptions(suppress=True)
from Classes.flexloadtypes import Storage, Shiftable, Interruptible, Elastic

M = 100000
prec = 6

#Stack together J matrix for summation
#Includes transition function
#Order : all discharge, all null, all charge
def form(J_slice,inters):
    J_matrix = np.hstack((J_slice,np.vstack((J_slice[1:,:],np.ones((1,J_slice.shape[1]))*M))))
    return J_matrix

#Create J (cost to go) from V (value action matrix)
def get_J(V_a,last):
    #Terminal costs - no actions possible and V=J
    if last:
        return V_a
    else:
        #V(a) is ordered by action
        J_slice = np.zeros((V_a.shape[0],0))
        #Go through number of interruptible loads and retrieve minimum // restack
        no_inter = int(V_a.shape[1]/2) #/2 because dispatch or no dispatch
        for mat in range(no_inter):
            v_a = V_a[:,[mat,no_inter+mat]]
            j = np.amin(v_a,axis=1).reshape((V_a.shape[0],1))
            J_slice = np.hstack((J_slice,j))       
        return J_slice

#Recursive solving of optimization
#Matrices for multiple interruptible loads next to each other
def update_inter_stoch(C,shapeC,inters,p_ind,p_array,probs,t0,t): #,last_period=None):
    #Stops when end of day (end of interval "repeat") is reached
    if t > t0 and t%shapeC.shape[1] == 0: #t == min(last_period+1,t0 + shapeC.shape[1]):
        #Terminal costs
        #Should not be reached since only load profiles upon which we can decide in tau=0 are considered
        #Condition: MPC horizon > repeat > max(lp.duration)
        J = np.ones(((inters[:,0].max()+1),inters.shape[0]))*M #Terminal costs of M
        #J_T = 0 only if exact terminal state has been reached
        for i in range(inters.shape[0]):
            J[inters[i,0],i] = 0
        return J
    else:
        C_mod = C*(np.hstack((shapeC[:,t%shapeC.shape[1]],shapeC[:,t%shapeC.shape[1]]))+p_array[p_ind,0])
        exp_V = C_mod
        for p_next in range(p_array.shape[0]):
            if probs[t-t0,p_ind,p_next] > 0.0:
                exp_V +=  probs[t-t0,p_ind,p_next] * form(get_J(update_inter_stoch(C,shapeC,inters,p_next,p_array,probs,t0,t+1),(t+1)%shapeC.shape[1]==0),inters)
        return exp_V

#Recursive solving of optimization
#Matrices for multiple lps loads next to each other
#uses absolute index as stopping condition
def update_lp(C,shapeC,inters,p_ind,p_array,probs,t0,t,last_period):
    #Stops when period after end of last active load is reached
    if t == (last_period+1):
        J = np.ones(((inters[:,0].max()+1),inters.shape[0]))*M #Terminal costs of M
        #J_T = 0 only if exact terminal state has been reached
        for i in range(inters.shape[0]):
            J[inters[i,0],i] = 0
        return J
    else:
        C_mod = C*(np.hstack((shapeC[:,t%shapeC.shape[1]],shapeC[:,t%shapeC.shape[1]]))+p_array[p_ind,0])
        exp_V = C_mod
        for p_next in range(p_array.shape[0]):
            if probs[t-t0,p_ind,p_next] > 0.0:
                exp_V +=  probs[t-t0,p_ind,p_next] * form(get_J(update_lp(C,shapeC,inters,p_next,p_array,probs,t0,t+1,last_period),t==last_period),inters)
        return exp_V

def get_lps(list_inter,t0):
    inters = np.empty([0,5])
    for inter in list_inter:
        #inters: len lp / start / end / state / active load
        inters = np.vstack((inters,np.array([[inter.duration,inter.start,inter.end,0,0.0]])))
    inters = inters.astype(int)
    
    #update absolute indices for start and end - leave at first period, only update with start of RL
    for i in range(inters.shape[0]):
        if inters[i,2] < t0:
            inters[i,1] += list_inter[i].repeat
            inters[i,2] += list_inter[i].repeat 
    return inters

#Cost matrix for inter and shift (always in that order)
def get_costM(lps,list_lp):
    #general
    c0 = np.ones((max(lps[:,0])+1,lps.shape[0]))*M
    c = np.ones((max(lps[:,0])+1,lps.shape[0]))*M
    #construct shift cost
    shapeC = np.ones((len(list_lp),list_lp[0].repeat))*M
    for lp in list_lp:
        col = list_lp.index(lp)
        if isinstance(lp,Interruptible):
            c0[:,col] = 0.0
        elif isinstance(lp,Shiftable):
            c0[0,col] = 0.0
            c0[lp.duration,list_lp.index(lp)]= 0.0
        else:
            sys.exit('LP type not recognized')
        for j in range(lp.duration):
            c[j,list_lp.index(lp)] = lp.power[j]
        for k in range(lp.repeat):
            if lp.start <= k <= lp.end:
                shapeC[list_lp.index(lp),k] = lp.costs[k-lp.start]
    Ch = np.hstack((c0,c))
    return Ch, shapeC

#All load responses together
def get_optaction(inters,list_inter,V,df_sol_inter,df_sol_shift,freq,p_net,t):
    #get optimum action given current state
    agg_inter = 0.0
    agg_shift = 0.0
    no_i = 0
    for i in range(inters.shape[0]):
        #first index: current state x
        J_red = V[inters[i,3],[i,inters.shape[0]+i]]
        #If not active and cost vector M
        if J_red.min() > M/100:
            min_ind = 0
        #If possibly active and c<M
        else:
            min_ind = np.where(J_red == J_red.min())[0].max()
        #min_ind - 1: -1 for discharge / 0 null / 1 charge
        #Active load
        inters[i,4] = min_ind
        if isinstance(list_inter[i],Interruptible):
            agg_inter += list_inter[i].power[inters[i,3]]*min_ind
            no_i += 1
        elif isinstance(list_inter[i],Shiftable):
            agg_shift += list_inter[i].power[inters[i,3]]*min_ind#Update new state
        inters[i,3] = inters[i,3] + min_ind
    #sum of all active load / number of active loads / costs
    df_sol_inter.loc[t] = [0,agg_inter,inters[:no_i,4].sum(),agg_inter*p_net]#reset interruptibles active load after each period
    df_sol_shift.loc[t] = [0,agg_shift,inters[no_i:,4].sum(),agg_shift*p_net]#reset interruptibles active load after each period
    inters[:,4] = 0
    #reset interruptibles state after end of a cycle
    #update absolute index
#    if newday:
#        inters[:,1] += freq
#        inters[:,2] += freq
#        inters[:,3] = 0 - already done by general_mpc
    return df_sol_inter, df_sol_shift, inters

#inters = lps
def get_optaction_sep(inters,list_inter,V,df_sol_inter,df_sol_shift,freq,p_net,t):
    #get optimum action given current state
    no_i = 0
    no_s = 0
    nointer = True
    noshift = True
    for i in range(inters.shape[0]):
        #first index: current state x
        J_red = V[inters[i,3],[i,inters.shape[0]+i]].round(3)
        #find min_ind - index minimizing operating costs
        #If not active and cost vector M
        if J_red.min() > M/100:
            min_ind = 0 #non-active if cost of operating is M
        #If possibly active and c<M
        else:
            min_ind = np.argmin(J_red)
        #min_ind - 1: -1 for discharge / 0 null / 1 charge
        #Active load
        inters[i,4] = min_ind
        if isinstance(list_inter[i],Interruptible):
            nointer= False
            try:
                df_sol_inter.at[t,df_sol_inter.columns[no_i]] = list_inter[i].power[inters[i,3]]*min_ind
            except:
                pass
            no_i += 1
            
        elif isinstance(list_inter[i],Shiftable):
            noshift = False
            try:
                df_sol_shift.at[t,df_sol_shift.columns[no_s]] = list_inter[i].power[inters[i,3]]*min_ind
            except:
                pass
            no_s += 1
            
        inters[i,3] = inters[i,3] + min_ind
    #sum of all active load / number of active loads / costs
    inters[:,4] = 0 #reset interruptibles active load after each period
    #reset interruptibles state after end of a cycle
    #update absolute index
    if nointer:
        df_sol_inter.at[t,'None'] = 0.0
    if noshift:
        df_sol_shift.at[t,'None'] = 0.0
    return df_sol_inter, df_sol_shift, inters

#No df_sol
def get_optaction_RL(inters,list_inter,V,newday,freq,p_net,t):
    #get optimum action given current state
    agg_inter = 0.0
    agg_shift = 0.0
    no_i = 0
    if V.shape[1] == 2*inters.shape[0]:
        for i in range(inters.shape[0]):
            #first index: current state x
            J_red = V[inters[i,3],[i,inters.shape[0]+i]]
            #If not active and cost vector M
            if J_red.min() > M/100:
                min_ind = 0
            #If possibly active and c<M
            else:
                min_ind = np.where(J_red == J_red.min())[0].max()
            #min_ind - 1: -1 for discharge / 0 null / 1 charge
            #Active load
            inters[i,4] = min_ind
            if isinstance(list_inter[i],Interruptible):
                agg_inter += list_inter[i].power[inters[i,3]]*min_ind
                no_i += 1
            elif isinstance(list_inter[i],Shiftable):
                agg_shift += list_inter[i].power[inters[i,3]]*min_ind#Update new state
            inters[i,3] = inters[i,3] + min_ind
        inters[:,4] = 0
    #reset interruptibles state after end of a cycle
    #update absolute index
    if newday:
        inters[:,1] += freq
        inters[:,2] += freq
        inters[:,3] = 0
    return agg_inter, agg_shift, inters

def initialize_lp(dict_load, df_data, runset, loads_sep):
    list_inter = dict_load['list_inter']
    list_shift = dict_load['list_shift']
    list_lp = dict_load['list_lp']
    h0 = int(df_data.index[0])
    if loads_sep:
        cols = ['I'+str(i)+'_'+str(l.duration)+'_'+str(l.power[:4])+'_'+str(l.start)+'_'+str(l.end) for i,l in zip(range(len(list_inter)),list_inter)]
        df_sol_inter = pd.DataFrame(columns=cols)
        cols = ['S'+str(i)+'_'+str(l.duration)+'_'+str(l.power[:4])+'_'+str(l.start)+'_'+str(l.end) for i,l in zip(range(len(list_shift)),list_shift)]
        df_sol_shift = pd.DataFrame(columns=cols)  # Only saves realized states and decisions
    else:
        h0 = int(df_data.index[0])
        df_sol_inter = pd.DataFrame(index=range(h0, h0+len(df_data)-runset.mpc+1),columns=['L','u','x','min_costs'],data=0.0)  # Only saves realized states and decisions
        df_sol_shift = pd.DataFrame(index=range(h0, h0+len(df_data)-runset.mpc+1),columns=['L','u','x','min_costs'],data=0.0)  # Only saves realized states and decisions
    if len(list_lp) > 0:
        lps = get_lps(list_lp,df_data.index[0])
        Ch, shapeC = get_costM(lps,list_lp)
    else:
        lps = Ch = shapeC = np.nan
    return list_lp, df_sol_inter, df_sol_shift, lps, Ch, shapeC