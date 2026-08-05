import numpy as np


def super_fast_choice_cum(cumulative_probs, rng):
    """
    probs should be probability distribution along columns, and along row different instances
    sample from this distribution
    we are using later on cumulative probs because its faster, it can be written in one line
    """
    
    size=np.shape(cumulative_probs)[1]
    #get_time=time.perf_counter()

    #cumulative_probs=np.cumsum(probs,axis=0)

    #print(time.perf_counter()-get_time)


    x=rng.random(size)

    ##pick according to cumulative_probs

    ##cumulative probs needs to add to 1, such that last element is never true

    ##else argmin will return 0 which is inccorect

    res=np.argmin(cumulative_probs<x,axis=0)
    

    return res





def generate( n, error_rate, rng,qudit):
    #rng = np.random.default_rng() if rng is None else rng

    
    probs=np.zeros([qudit,n])
    ##identity

    probs[0,:]=1-error_rate

    ##errors, for qudit there are qudit-1 errors for X error ladder operator 

    probs[1:,:]=error_rate/(qudit-1)

        
    cumulative_probs=np.cumsum(probs,axis=0)



    ##0: Identity, 1: X, 2: Z, 3:Y

    #get_time=time.perf_counter()

    #error_pauli= np.array(super_fast_choice([p_i,p_x,p_z,p_y],rng=rng),dtype=np.int8)

    
    ##directly feed in cumulative prob to save time

    error= np.array(super_fast_choice_cum(cumulative_probs,rng=rng),dtype=np.int8)
    #print(time.perf_counter()-get_time)



    return error




rng=np.random.default_rng()

error_rate=0.1 ##physical error rate for qudits