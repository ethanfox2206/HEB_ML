import numpy as np
import pymatgen.core as mg


def features_generator(string):
    comp = mg.Composition(string)
    num_elements=len(comp.element_composition)
    elements=[]   # elements
    ratio=[]      # fraction
    oxydation=[]  # oxidation states
    tempcount=1

    for ii in range(num_elements):
        etemp=str(comp.elements[ii])
        elements.append(etemp)
        etemp=mg.Element(etemp)
        
        rtemp=comp.get_atomic_fraction(etemp)
        ratio.append(rtemp)
        
        oxydation.append(rtemp*np.array(etemp.common_oxidation_states))
        tempcount=tempcount*len(oxydation[ii])
    
    composition = np.array(ratio)/sum(ratio)
    
    L0 = len(elements)
    L2 = np.linalg.norm(composition,ord=2)
    L3 = np.linalg.norm(composition,ord=3)
    
    atomic_number= []
    for atom in elements:
        atomic_number.append(mg.Element(atom).number)
        
    atomic_number_min = float(min(atomic_number))
    atomic_number_max = float(max(atomic_number))
    atomic_number_range = atomic_number_max-atomic_number_min
    temp = np.array(atomic_number)
    atomic_number_fwm = np.dot(composition,temp)
    temp = abs(temp-atomic_number_fwm) 
    atomic_number_ad = np.dot(composition,temp)

    atomic_mass= []
    for atom in elements:
        atomic_mass.append(mg.Element(atom).atomic_mass)
        
    atomic_mass_min = float(min(atomic_mass))
    atomic_mass_max = float(max(atomic_mass))
    atomic_mass_range = atomic_mass_max-atomic_mass_min
    temp = np.array(atomic_mass)
    atomic_mass_fwm = np.dot(composition,temp)
    temp = abs(temp-atomic_mass_fwm) 
    atomic_mass_ad = np.dot(composition,temp)

    column= []
    for atom in elements:
        column.append(mg.Element(atom).group)
        
    column_min = float(min(column))
    column_max = float(max(column))
    column_range = column_max-column_min
    temp = np.array(column)
    column_fwm = np.dot(composition,temp)
    temp = abs(temp-column_fwm) 
    column_ad = np.dot(composition,temp)

    row= []
    for atom in elements:
        row.append(mg.Element(atom).row)
        
    row_min = float(min(row))
    row_max = float(max(row))
    row_range = row_max-row_min
    temp = np.array(row)
    row_fwm = np.dot(composition,temp)
    temp = abs(temp-row_fwm) 
    row_ad = np.dot(composition,temp)
    
    atomic_radius= []
    for atom in elements:
        atomic_radius.append(mg.Element(atom).atomic_radius)
        
    atomic_radius_min = float(min(atomic_radius))
    atomic_radius_max = float(max(atomic_radius))
    atomic_radius_range = atomic_radius_max-atomic_radius_min
    temp = np.array(atomic_radius)
    atomic_radius_fwm = np.dot(composition,temp)
    temp = abs(temp-atomic_radius_fwm) 
    atomic_radius_ad = np.dot(composition,temp)
    
    X= []
    for atom in elements:
        X.append(mg.Element(atom).X)
        
    X_min = float(min(X))
    X_max = float(max(X))
    X_range = X_max-X_min
    temp = np.array(X)
    X_fwm = np.dot(composition,temp)
    temp = abs(temp-X_fwm) 
    X_ad = np.dot(composition,temp)    
    
    s_val = []
    for atom in elements:
        str1=mg.Element(atom).electronic_structure
        pos1 = str1.find('s')
        str1 = str1[pos1:]
        pos2 = str1.find('.')
        if (pos1 == -1):
            s_val.append(0)
        else:
            if (pos2 != -1):
                s_val.append(int(str1[1:pos2]))
            else:
                s_val.append(int(str1[1:]))
    s_val_min = float(min(s_val))
    s_val_max = float(max(s_val))
    s_val_range = s_val_max-s_val_min
    temp = np.array(s_val)
    s_val_fwm = np.dot(composition,temp)
    temp = abs(temp-s_val_fwm) 
    s_val_ad = np.dot(composition,temp)    

    p_val = []
    for atom in elements:
        str1=mg.Element(atom).electronic_structure
        pos1 = str1.find('p')
        str1 = str1[pos1:]
        pos2 = str1.find('.')
        if (pos1 == -1):
            p_val.append(0)
        else:
            if (pos2 != -1):
                p_val.append(int(str1[1:pos2]))
            else:
                p_val.append(int(str1[1:]))
    p_val_min = float(min(p_val))
    p_val_max = float(max(p_val))
    p_val_range = p_val_max-p_val_min
    temp = np.array(p_val)
    p_val_fwm = np.dot(composition,temp)
    temp = abs(temp-p_val_fwm) 
    p_val_ad = np.dot(composition,temp)   
    
    d_val = []
    for atom in elements:
        str1=mg.Element(atom).electronic_structure
        pos1 = str1.find('d')
        str1 = str1[pos1:]
        pos2 = str1.find('.')
        if (pos1 == -1):
            d_val.append(0)
        else:
            if (pos2 != -1):
                d_val.append(int(str1[1:pos2]))
            else:
                d_val.append(int(str1[1:]))
    d_val_min = float(min(d_val))
    d_val_max = float(max(d_val))
    d_val_range = d_val_max-d_val_min
    temp = np.array(d_val)
    d_val_fwm = np.dot(composition,temp)
    temp = abs(temp-d_val_fwm) 
    d_val_ad = np.dot(composition,temp)
    
    f_val = []
    for atom in elements:
        str1=mg.Element(atom).electronic_structure
        pos1 = str1.find('f')
        str1 = str1[pos1:]
        pos2 = str1.find('.')
        if (pos1 == -1):
            f_val.append(0)
        else:
            if (pos2 != -1):
                f_val.append(int(str1[1:pos2]))
            else:
                f_val.append(int(str1[1:]))
    f_val_min = float(min(f_val))
    f_val_max = float(max(f_val))
    f_val_range = f_val_max-f_val_min
    temp = np.array(f_val)
    f_val_fwm = np.dot(composition,temp)
    temp = abs(temp-f_val_fwm) 
    f_val_ad = np.dot(composition,temp)
    
    # for (c)
    val = np.array(s_val) + np.array(p_val) + np.array(d_val) + np.array(f_val)
    denominator=np.dot(val,composition)
    temp = np.array(s_val)
    s_val_occ = np.dot(temp,composition)/denominator
    temp = np.array(p_val)
    p_val_occ = np.dot(temp,composition)/denominator
    temp = np.array(d_val)
    d_val_occ = np.dot(temp,composition)/denominator
    temp = np.array(f_val)
    f_val_occ = np.dot(temp,composition)/denominator
    
    # for (d)
    if(num_elements == 1):
        isionic = 0
    else:
        for ii in range(num_elements):
            factor = int(tempcount/len(oxydation[ii]))
            oxydation[ii]=np.array(list(oxydation[ii])*factor)

        for ii in range(1,num_elements):
            oxydation[0] = np.vstack((oxydation[0], oxydation[ii]))
        
        isionic = 0
        if(min(abs(np.sum(oxydation[0],axis=0))) < 10**-8): isionic = 1
    
    # max ionic character:
    IC_list = []
    if(num_elements == 1):
        IC_max = 0
        IC_mean = 0
    else:
        for ii in range(0,num_elements):
            for jj in range(ii+1,num_elements):
            
                e1=str(comp.elements[ii])
                e2=str(comp.elements[jj])
        
                e1=mg.Element(e1)
                e2=mg.Element(e2)

                f1=comp.get_atomic_fraction(e1)
                f2=comp.get_atomic_fraction(e2)
               
                #get the electronegativity attribute:
                i1=e1.X
                i2=e2.X
        
                IC_list.append(1 - np.exp(-(i1-i2)**2/4))
        
        #    print(IC_list)
        IC_max = max(IC_list)
        
        # mean ionic character:
        IC_mean = 0.0
        for ii in range(num_elements):
            for jj in range(ii+1, num_elements):
                e1 = mg.Element(str(comp.elements[ii]))
                e2 = mg.Element(str(comp.elements[jj]))
                f1 = comp.get_atomic_fraction(e1)
                f2 = comp.get_atomic_fraction(e2)
                ic = 1 - np.exp(-(e1.X - e2.X)**2 / 4)
                IC_mean += f1 * f2 * ic
    
    return_dict = {
        'Material':string,
        'L0':L0,
        'L2':L2,
        'L3':L3,
        'atomic number min':atomic_number_min,
        'atomic number max':atomic_number_max,
        'atomic number range':atomic_number_range,
        'atomic number fwm':atomic_number_fwm,
        'atomic number ad':atomic_number_ad,
        'atomic mass min':atomic_mass_min,
        'atomic mass max':atomic_mass_max,
        'atomic mass range':atomic_mass_range,
        'atomic mass fwm':atomic_mass_fwm,
        'atomic mass ad':atomic_mass_ad,
        'column min':column_min,
        'column max':column_max,
        'column range':column_range,
        'column fwm':column_fwm,
        'column ad':column_ad,
        'row min':row_min,
        'row max':row_max,
        'row range':row_range,
        'row fwm':row_fwm,
        'row ad':row_ad,
        'atomic radius min':atomic_radius_min,
        'atomic radius max':atomic_radius_max,
        'atomic radius range':atomic_radius_range,
        'atomic radius fwm':atomic_radius_fwm,
        'atomic radius ad':atomic_radius_ad,
        'X min':X_min,
        'X max':X_max,
        'X range':X_range,
        'X fwm':X_fwm,
        'X ad':X_ad,
        's val min':s_val_min,
        's val max':s_val_max,
        's val range':s_val_range,
        's val fwm':s_val_fwm,
        's val ad':s_val_ad,
        'p val min':p_val_min,
        'p val max':p_val_max,
        'p val range':p_val_range,
        'p val fwm':p_val_fwm,
        'p val ad':p_val_ad,
        'd val min':d_val_min,
        'd val max':d_val_max,
        'd val range':d_val_range,
        'd val fwm':d_val_fwm,
        'd val ad':d_val_ad,
        'f val min':f_val_min,
        'f val max':f_val_max,
        'f val range':f_val_range,
        'f val fwm':f_val_fwm,
        'f val ad':f_val_ad,
        's val occ':s_val_occ,
        'p val occ':p_val_occ,
        'd val occ':d_val_occ,
        'f val occ':f_val_occ,
        'is ionic':isionic,
        'IC max':IC_max,
        'IC mean':IC_mean
    }
    
    return return_dict