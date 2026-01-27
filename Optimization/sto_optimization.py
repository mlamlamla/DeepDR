# -*- coding: utf-8 -*-
"""
Defines the dynamic programming for cost optimal storage dispatch

Costs are defined positively
Cost matrix ordering:
    - discharge / nothing / charge
    - within actions according to storage id
"""
#Import packages
import time
import numpy as np
import pandas as pd
np.set_printoptions(suppress=True)

M = 100000
prec = 6

dis_eff = 1.0
ch_eff = 1.0

#Stack together J matrix for summation
#Includes transition function
def form(J_slice,stos,shape0h,shapeMh,ineff_M_90):
    #Checks if rampig u is identical over storages and, if yes, uses faster approach
    uniform_u = (round(sum(stos[:,1]/max(stos[:,1])-1),prec) == 0)
    uniform_eff = False #(round(sum(stos[:,2]/max(stos[:,2])-1),prec) == 0)
    #easy approach (but check if used intensivly!)
    if uniform_u and uniform_eff:
        J_slice_eff = np.zeros((J_slice.shape[0],0))
        for i in range(J_slice.shape[1]):
            J_slice_eff = np.hstack((J_slice_eff,np.dot(ineff_M_90,J_slice[:,i])))
        J_matrix = np.zeros((J_slice_eff.shape[0],0))
        J_matrix = np.hstack((np.vstack((np.ones((1,J_slice_eff.shape[1]))*M,J_slice_eff[:-1,:])),J_slice_eff,np.vstack((J_slice_eff[1:,:],np.ones((1,J_slice.shape[1]))*M))))
    #evaluates each storage separately
    else:
        #Update for efficiencies - Having an soc tomorrow is worth only soc*eff
        for i in range(stos.shape[0]):
            if stos[i,2] == 90 or stos[i,2] == 0.9:
                J_slice[:,i] = np.dot(ineff_M_90,J_slice[:,i])
        #Rearrange for transition function
        J_dis = np.zeros((J_slice.shape[0],0))
        J_ch = np.zeros((J_slice.shape[0],0))
        for i in range(stos.shape[0]):
            #J_slice[0,i] and J_slice[-1,i] instead of M for partial charging/discharging
            #all states soc <= u_max lead to J_0
            J_dis = np.hstack((J_dis,np.vstack((np.ones((stos[i,1],1))*J_slice[0,i],J_slice[:-stos[i,1],i:i+1]))))
            #J_dis[:, -1][J_dis[:, -1] < 0] = dis_eff*J_dis[:,-1][J_dis[:,-1] < 0]
            #all states soc >= (soc_max-u_max) lead to J_SOC_max
            len_addrows = J_slice.shape[0] - (stos[i,0] - stos[i,1]) - 1
            J_ch = np.hstack((J_ch,np.vstack((J_slice[stos[i,1]:(stos[i,0]+1),i:i+1],np.ones((len_addrows,1))*J_slice[stos[i,0],i]))))
            #J_ch[:, -1][J_ch[:, -1] < 0] = ch_eff * J_ch[:, -1][J_ch[:, -1] < 0]
        J_matrix = np.hstack((J_dis,J_slice,J_ch))
    
    #J_matrix = J_matrix * shape0h
    #J_matrix = J_matrix + shapeMh
    return J_matrix

#Create J (cost to go) from V (value action matrix)
def get_J(V_a,last):
    #Terminal costs - no actions possible and V=J
    if last:
        return V_a
    else:
        #V(a) is ordered by action
        J_slice = np.zeros((V_a.shape[0],0))
        #Go through number of storages and retrieve minimum // restack
        no_sto = int(V_a.shape[1]/3)
        for mat in range(no_sto):
            v_a = V_a[:,[mat,no_sto+mat,2*no_sto+mat]]
            j = np.amin(v_a,axis=1).reshape((V_a.shape[0],1))
            J_slice = np.hstack((J_slice,j))       
        return J_slice

#Recursive solving of optimization
#Matrices for multiple storages next to each other
def update_storage_stoch(C,stos,p_ind,p_array,probs,t,shape0,shapeM,ineff_M_90):
    if t == min(len(probs),2*int(max(stos[:,0]/stos[:,1]))): #Max horizon: full storage cycle
        exp_p = p_array[p_ind][0]
        soc = np.arange(max(stos[:,0])+1)
        J = - dis_eff * np.array(([soc]*stos.shape[0])).transpose() * exp_p
        J = J*shape0+shapeM
        return J
    else:
        C_mod = C.copy()
        # Modify for actual payments
        C_mod[:, 0:int(C_mod.shape[1] / 3)][C_mod[:, 0:int(C_mod.shape[1] / 3)] < 0] = dis_eff * C_mod[:, 0:int(
            C_mod.shape[1] / 3)][C_mod[:, 0:int(C_mod.shape[1] / 3)] < 0]
        C_mod[:, 2*int(C_mod.shape[1] / 3):][C_mod[:, 2*int(C_mod.shape[1] / 3):] < 10000] = 1/ch_eff * C_mod[:, 2*int(
            C_mod.shape[1] / 3):][C_mod[:, 2*int(C_mod.shape[1] / 3):] < 10000]
        exp_V = C_mod*p_array[p_ind,0]
        # Plan ahead
        for p_next in range(p_array.shape[0]):
            if probs[t,p_ind,p_next] > 0.0:
                exp_V +=  probs[t,p_ind,p_next] * form(get_J(update_storage_stoch(C,stos,p_next,p_array,probs,t+1,shape0,shapeM,ineff_M_90),(t == (min(len(probs),2*int(max(stos[:,0]/stos[:,1])))-1))),stos,shape0,shapeM,ineff_M_90)
        return exp_V

def get_stos(list_sto):
    stos = np.empty([0,5])
    for sto in list_sto:
        #stos: SOC_max / u_max / eff / SOC_0 / u_t
        stos = np.vstack((stos,np.array([[sto.SOC_max,sto.u_max,sto.eff*100,sto.SOC_t,0]])))
    #update if any of storages has non-100 efficiency
    #if sum(stos[:,2]) < stos.shape[0]*100:
    stos[:,0] = stos[:,0]*100
    stos[:,1] = stos[:,1]*100
    stos = stos.astype(int)
    return stos

def get_costM(stos):
    #preconstruct cost structure matrix (includes ramping weights u)
    c = np.ones((max(stos[:,0])+1,stos.shape[0]))*M
    Ch = np.hstack((c,c*0,c))
    for i in range(stos.shape[0]):
        #discharge
        Ch[:(stos[i,0]+1),i] = -stos[i,1]
        #charge
        Ch[:(stos[i,0]+1),2*stos.shape[0]+i] = stos[i,1] #for u!= 1
        #partial charging and discharging
        for u in range(stos[i,1]):
            Ch[u,i] = -u
            Ch[stos[i,0]-u,2*stos.shape[0]+i] = u
    return Ch

def get_transfct(stos):
    #Create matrix for transformation of inefficiencies
    #tranforms between J_t+1 (beginning of period) and J_t (end of period)
    ar_soc = np.arange(max(stos[:,0])+1)
    ar_soc_next = (ar_soc*0.9).round(0)
    global ineff_M_90
    ineff_M_90 = np.zeros((max(stos[:,0])+1,max(stos[:,0])+1))
    for j,w in enumerate(ar_soc_next):
        for i,v in enumerate(ar_soc):
            if ar_soc_next[j] == ar_soc[i]:
                ineff_M_90[j,i] = 1
                break
    return ineff_M_90

def get_shapes(stos):
    #Get shape matrix for slicing
    shape0 = np.ones((max(stos[:,0])+1,stos.shape[0]))
    shapeM = np.zeros((max(stos[:,0])+1,stos.shape[0]))
    for i in range(stos.shape[0]):
        for soc in range(stos[i,0]+1,shape0.shape[0]):
            shape0[soc,i] = 0
            shapeM[soc,i] = M
    return shape0, shapeM

def get_optaction(stos,V,df_sol_sto,p_net,t):
    #get optimum action by current soc
    for i in range(stos.shape[0]):
        J_red = V[stos[i,3],[i,stos.shape[0]+i,2*stos.shape[0]+i]]
        min_ind = np.where(J_red == J_red.min())[0].min()
        #min_ind - 1: -1 for discharge / 0 null / 1 charge
        new_soc = min(max(stos[i,3] + (min_ind - 1)*stos[i,1],0),stos[i,0])
        stos[i,4] = new_soc - stos[i,3]
    #update soc (end of period)
    stos[:,3] = (stos[:,3] + stos[:,4])
    df_sol_sto.loc[t] = [0, stos[:,4].sum()/100,stos[:,3].sum()/100,stos[:,4].sum()*p_net/100]
    #update SOC
    stos[:,3] = stos[:,3]*stos[:,2]/100
    stos[:,4] = 0
    return df_sol_sto, stos

def get_optaction_sep(stos,V,df_sol_sto,p_net,t):
    #get optimum action by current soc
    for i in range(stos.shape[0]):
        J_red = V[stos[i,3],[i,stos.shape[0]+i,2*stos.shape[0]+i]].round(3)
        #min_ind = np.where(J_red == J_red.min())[0].min()
        min_ind = np.argmin(J_red)
        #min_ind - 1: -1 for discharge / 0 null / 1 charge
        new_soc = min(max(stos[i,3] + (min_ind - 1)*stos[i,1],0),stos[i,0])
        stos[i,4] = new_soc - stos[i,3] # Change in battery / this is not what you can actually bill
    #update soc (end of period)
    stos[:,3] = (stos[:,3] + stos[:,4])
    # this is what you can actually bill /measured at meter
    df_sol_sto.loc[t] = stos[:,4]/100
    for col in df_sol_sto.columns:
        if df_sol_sto[col].loc[t] > 0: # charge: apply charging
            df_sol_sto[col].loc[t] = df_sol_sto[col].loc[t]/ch_eff
        elif df_sol_sto[col].loc[t] < 0: # discharge
            df_sol_sto[col].loc[t] = df_sol_sto[col].loc[t] * dis_eff
    #update SOC
    stos[:,3] = stos[:,3]*stos[:,2]/100 # storage inefficiency
    stos[:,4] = 0
    return df_sol_sto, stos

def get_optaction_RL(stos,V,p_net,t):
    #get optimum action by current soc
    for i in range(stos.shape[0]):
        J_red = V[stos[i,3],[i,stos.shape[0]+i,2*stos.shape[0]+i]]
        min_ind = np.where(J_red == J_red.min())[0].min()
        #min_ind - 1: -1 for discharge / 0 null / 1 charge
        new_soc = min(max(stos[i,3] + (min_ind - 1)*stos[i,1],0),stos[i,0])
        stos[i,4] = new_soc - stos[i,3]
    #update soc (end of period)
    stos[:,3] = (stos[:,3] + stos[:,4])
    u_sto = stos[:,4].sum()/100
    #update SOC
    stos[:,3] = stos[:,3]*stos[:,2]/100
    stos[:,4] = 0
    return u_sto, stos

def initialize_sto(dict_load, df_data, runset, loads_sep):
    list_sto = dict_load['list_sto']
    h0 = int(df_data.index[0])
    if loads_sep:
        cols = ['Sto'+str(i)+'_'+str(l.SOC_max)+'_'+str(l.u_max)+'_'+str(l.eff) for i,l in zip(range(len(list_sto)),list_sto)]
        df_sol_sto = pd.DataFrame(index=range(h0, h0+len(df_data)-runset.mpc+1),columns=cols,data=0.0)  # Only saves realized states and decisions
    else:
        h0 = int(df_data.index[0])
        df_sol_sto = pd.DataFrame(index=range(h0, h0+len(df_data)-runset.mpc+1),columns=['L','u','x','min_costs'],data=0.0)  # Only saves realized states and decisions
    if len(list_sto) > 0:
        stos = get_stos(list_sto)
        Chsto = get_costM(stos)
        ineff_M_90 = get_transfct(stos)
        shape0, shapeM = get_shapes(stos)  
    else:
        stos = Chsto = ineff_M_90 = shape0 = shapeM = np.nan
    return list_sto, df_sol_sto, stos, Chsto, ineff_M_90, shape0, shapeM