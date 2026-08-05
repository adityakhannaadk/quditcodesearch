import mip
import numpy as np 
import time
import scipy

class MIP_decoder():

    
    def __init__(self,
                 parity_check_matrix,
                 probabilities,
                 qudit=2,
                 max_time=0,
                 retries=2,
                 ):


        #import mip

        

        self.qudit=qudit
        


        self.parity_check_matrix=parity_check_matrix
        
        
        def log_weights_2(x,y, eps=1e-20):
            weights = np.log(
                (x + eps) / (y + eps)
            )
            return weights
        
        
        ##probabilities is the prob per possible error

        ##for qudits, we have qudits-1 possible errors, so total error rate is (qudit-1)*probabilities

        
        self.weight_error=-log_weights_2(probabilities,1-(self.qudit-1)*probabilities)
        ##weights are positive as we are minimizing (i.e. 0 error is minimal solution)

        
        #print(self.weight_error)

        
        
        self.retries=retries
        
        
        if(max_time==0):
            self.max_time=mip.INF
        else:
            self.max_time=max_time
        




    def decode(self, syndrome: np.ndarray, **kwargs) -> np.ndarray:
        """Get X and Z corrections given code and measured syndrome."""
        


        syndrome = np.array(syndrome, dtype=int)
        
        

        decoder_time=time.perf_counter()

        weight_error=self.weight_error
        qudit=self.qudit
        stab=self.parity_check_matrix#.toarray()

        
        #stab=scipy.sparse.bmat(stab.toarray(),format='csr',dtype=int)

        
        #print(stab)

        

        
        #print(stab.toarray())

    
        #start_time=time.time()

        # number of qubits

        n = stab.shape[1]
        # number of stabilizers

        m = stab.shape[0]
        
        #print(stab)

        
        assert len(syndrome)==m
        

        if(len(weight_error)>0):
            
            assert len(weight_error)==n
            weight_tmp=weight_error
        else:
            weight_tmp=np.ones(n)
            

        
        #print(weight_err[0])

            
        #print(weight_err)

        # maximum stabilizer weight

        wstab = np.max([np.sum((stab[i,:])!=0) for i in range(m)])
    	# weight of the logical operator

        #print(wstab)

    	# how many slack variables are needed to express orthogonality constraints modulo qudit

        num_anc_stab = int(np.ceil(np.log((qudit-1)**2*wstab+qudit+1)/np.log(qudit)))
        #print(num_anc_stab)

        #print(stab.toarray())

        #print(num_anc_stab,num_anc_logical)

    	# total number of variables

        num_var = n + m*num_anc_stab 
        
        

                    
        for rep in range(self.retries):

            weight_err=weight_tmp#*(0.1+np.random.rand()*0.9)


        
            model = mip.Model()
            model.verbose = 0
            ##variables, 

            ##restriction between 0 and qudit-1

            x = [model.add_var(var_type=mip.INTEGER,lb=0,ub=qudit-1) for i in range(num_var)]
            
    
            
            #x = [model.add_var(var_type=CONTINUOUS) for i in range(num_var)]

            ##minimze weight on non-slack variables

            ##we want to have the logical error with minimal support

            ##there is no difference between 1,2,..,qudit-1 values, so we need to add the !=0

            ##if x is 0, it is counted as False=0, else 1

            if(qudit==2):
                model.objective = mip.minimize(mip.xsum(weight_err[i]*x[i] for i in range(n)))

            else:
                
                # ##the constraint must be chosen such that when x[i]!=0, the minimziation yields 1, else 0

                # ##cannot use miniization over x[i] for qudits as it can take higher values!

                
                y=[[model.add_var(var_type=mip.INTEGER,lb=0,ub=1) for j in range(qudit-1) ] for i in range(n)]
                
                for i in range(n):
                    ##ensures that ys are 0 when x=0, else one of the ys>0

                    model+= x[i]-mip.xsum((j+1)*y[i][j] for j in range(qudit-1)) ==0
                    
                    ##this ensures that only one y is triggered at a time, so that we can use as a hamming weight

                    model+= mip.xsum(y[i][j] for j in range(qudit-1)) <=1
                    
                ##this is 0 when x=0, else 1

                ##this is exactly the hamming weight, i.e. indicating whether x[i] differs from 0

                ##here we assume that each possible error on the qudits (quidt-1 in total) is equally likely

                model.objective = mip.minimize(mip.xsum(weight_err[i]*mip.xsum(y[i][j] for j in range(qudit-1)) for i in range(n) ))

                # raise NameError("Not implemented for qudits",qudit)

        
            #print(syndrome)

            weight_stab=[]
        	# orthogonality to rows of stab constraints

            for row in range(m): ##go through stabilizers

                #weight = [0]*num_var

                weight = np.zeros(num_var,dtype=int)
                
                # if(scipy.sparse.issparse(stab)):

                #     supp = stab[row,:].nonzero()[1] ##support of stabilizer

                # else:

                #     supp = np.nonzero(stab[row,:])[0] ##support of stabilizer

                #print(supp)

                # for q in supp:

                #     weight[q] = stab[row,q]%qudit

                    
            
                if(scipy.sparse.issparse(stab)):
                    tmp=stab[row,:].toarray()
                else:
                    tmp=stab[row,:]
                
                weight[:n]=tmp#%qudit

    
                ##slack variables to account for modulo qudit

                cnt = 1
                for q in range(num_anc_stab):
                    ##slack variables which give modulo qudit

                    weight[n + row*num_anc_stab +q] = -(qudit**cnt)#(1<<cnt)## -2**cnt

                    cnt+=1
                ##match syndrome

                model+= mip.xsum(weight[i] * x[i] for i in range(num_var)) == syndrome[row]
                weight_stab.append(list(weight))
        
        
            
        
            #max_time=0

            
            res=model.optimize(max_seconds=self.max_time)
            
            #end_time=time.time()-start_time

            
            #print(res)

            
            #print(res==res.NO_SOLUTION_FOUND)

            
            if(res==res.NO_SOLUTION_FOUND):
                correction_opt=[]
                print("No solution found (TIMEOUT)",syndrome)
            
            elif(res==res.INFEASIBLE):
                print("Infeasible",syndrome)
                correction_opt=[]
            elif(res==res.OPTIMAL or res==res.FEASIBLE):
            
                #print(weight)

                #print(weight_stab)

            
                #print([x[i].x for i in range(n)])

            
                ##we want to have the logical error with minimal support

                ##there is no difference between 1,2,..,qudit-1 values, so we need to add the !=0

                ##if x is 0, it is counted as False=0, else 1

                correction_opt = np.array([x[i].x for i in range(n)])
            else:
                print("Got other error",res)
                correction_opt=[]
            #print(correction_opt)

            
            #print([x[i].x for i in range(num_var)])

            
            # print([(weight[i] * x[i]).x for i in range(num_var)])

        
    
            sub_optimal_errors=[]
            
            if(len(correction_opt)>0):
                ##suceeded

                break
            else:
                print("MIP failed, retry",rep+1)
            if(rep==self.retries-1):
                ##did not suceed

                print("Decoding with MIP failed",rep+1,"times, assume zero correction")
                correction_opt=np.zeros(n,dtype=np.int8)

            

        decoder_time=time.perf_counter()-decoder_time
        



        return correction_opt,decoder_time