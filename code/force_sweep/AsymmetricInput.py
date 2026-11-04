cimport configparser

def main(): 

    # read in parameters
    cfg = configparser.ConfigParser()
    cfg.read('cfg.ini')

    fraction_negative_curve = float(cfg['_']['negative_curve_fraction']) 
    reduced_head_diameter = float(cfg['_']['reduced_head_diameter']) 
    seed = int(cfg['_']['seed'])
    # pressure = float(cfg['_']['pressure'])
    temperature = float(cfg['_']['temperature']) 
    
    force_strength = float(cfg['_']['force_strength'])
    force_duration = int(cfg['_']['force_duration'])

    # if fraction_bilayer ==0.0:
    #     if km==0.:
    #         temperature=1.2    
    #     else:
    #         temperature=1.3+(km/10.)
    # elif fraction_bilayer ==1.0:
    #     temperature=1.1 
    # else:                           # Any time there is a micture between bilayers and bolapipids, to match miguel figures lets only use this for when kbola=2 and T=1.3
    #     temperature= 1.3            # From miguel paper membrane is fluid for this case from bilayer fractions>=0.1

    sigma = 1
    omega = 1.5
    epsilon=1./temperature
    
    sigma_11=sigma*0.95 * 2**(1/6)
    cutoff_11=sigma_11
    
    sigma_12=sigma*0.95 * 2**(1/6) 
    cutoff_12=sigma_12

    sigma_22=sigma * 2**(1/6)
    cutoff_22=sigma_22+omega
    
    sigma_33=sigma*reduced_head_diameter * 2**(1/6)
    cutoff_33=sigma_33
    
    sigma_23=sigma*reduced_head_diameter * 2**(1/6)
    cutoff_23=sigma_23
    
    #sigma_13=(sigma_11+sigma_33)/2                             # simple mixing rule
    sigma_13=sigma*reduced_head_diameter * 2**(1/6)             # same as sigma_23 (CD rule)
    cutoff_13=sigma_13                  



    outfile='in.local'
    f=open(outfile,'w') #open for writing, appending to the end of file if it exists
    f.write("processors * * 1" + '\n')
    f.write('\n')
    f.write("units lj" + '\n')
    f.write("atom_style angle" + '\n')
    f.write("dimension 3" + '\n')
    f.write("boundary p p p" + '\n')  
    f.write("timestep 0.1" + '\n')  
    f.write('\n')
    f.write("read_data vesicles.data" + '\n')  
    f.write("group all type 1 2 3 4 5 6" + '\n')  
    f.write("group vesicle_r type 1 2 3" + '\n')
    f.write("group vesicle_l type 4 5 6" + '\n')
    f.write("group heads type 1 4" + "\n")    
    f.write("group NIC_heads type 3 6" + "\n")
    f.write("bond_style hybrid fene" + '\n') 
    f.write("special_bonds lj 0.0 1.0 1.0" + '\n') 
    f.write("bond_coeff 1 fene 30.0 1.5 1.0 1.0" + '\n') 
    f.write('\n')
    f.write("angle_style hybrid harmonic" + '\n')  
    f.write("angle_coeff 1 harmonic 5.0 180.0" + '\n')    
    f.write('\n')
    f.write("comm_modify cutoff 2.0" + '\n')  
    f.write("pair_style soft 1.0" + '\n')
    f.write('\n')  
    f.write("pair_coeff * * 1 0.5" + '\n') 
    f.write("fix 1 all nve/limit 0.1" + '\n')  
    f.write("run 5000" + '\n')     
    f.write('\n')
    f.write("pair_coeff * * 3 0.7" + '\n') 
    f.write("fix 1 all nve/limit 0.1" + '\n')  
    f.write("run 5000" + '\n')     
    f.write('\n')
    f.write("pair_coeff * * 5 0.9" + '\n')  
    f.write("fix 1 all nve/limit 0.1" + '\n')  
    f.write("run 5000" + '\n')  
    f.write('\n')
    f.write("pair_coeff * * 7 1.0" + '\n')  
    f.write("fix 1 all nve/limit 0.01" + '\n')  
    f.write("run 5000" + '\n') 
    f.write('\n')
    f.write("pair_coeff * * 9 1.0" + '\n')  
    f.write("fix 1 all nve/limit 0.01" + '\n')  
    f.write("run 5000" + '\n') 
    f.write('\n')
    f.write("unfix 1" + '\n')  
    f.write("neigh_modify every 1 delay 1" + '\n')  
    f.write("timestep 0.01" + '\n')
    f.write("comm_modify cutoff 3.022462048309373" + '\n')  
    f.write("pair_coeff * * 0 0" + '\n')    
    f.write('\n')
    f.write("pair_style hybrid cosine/squared" + " " + str(cutoff_22)+ '\n')         # 1 head 2 tail 3 NIC head
    f.write("pair_coeff 1 1 cosine/squared" + " " + str(epsilon) + " " + str(sigma_11) + " " + str(cutoff_11) + " " + "wca\n")
    f.write("pair_coeff 1 2 cosine/squared" + " " + str(epsilon) + " " + str(sigma_12) + " " + str(cutoff_12) + " " + "wca\n")
    f.write("pair_coeff 1 3 cosine/squared" + " " + str(epsilon) + " " + str(sigma_13) + " " + str(cutoff_13) + " " + "wca\n")
    f.write("pair_coeff 2 2 cosine/squared" + " " + str(epsilon) + " " + str(sigma_22) + " " + str(cutoff_22) + " " + "wca\n")
    f.write("pair_coeff 2 3 cosine/squared" + " " + str(epsilon) + " " + str(sigma_23) + " " + str(cutoff_23) + " " + "wca\n")
    f.write("pair_coeff 3 3 cosine/squared" + " " + str(epsilon) + " " + str(sigma_33) + " " + str(cutoff_33) + " " + "wca\n\n")
    
    f.write("pair_coeff 4 4 cosine/squared" + " " + str(epsilon) + " " + str(sigma_11) + " " + str(cutoff_11) + " " + "wca\n")
    f.write("pair_coeff 4 5 cosine/squared" + " " + str(epsilon) + " " + str(sigma_12) + " " + str(cutoff_12) + " " + "wca\n")
    f.write("pair_coeff 4 6 cosine/squared" + " " + str(epsilon) + " " + str(sigma_13) + " " + str(cutoff_13) + " " + "wca\n")
    f.write("pair_coeff 5 5 cosine/squared" + " " + str(epsilon) + " " + str(sigma_22) + " " + str(cutoff_22) + " " + "wca\n")
    f.write("pair_coeff 5 6 cosine/squared" + " " + str(epsilon) + " " + str(sigma_23) + " " + str(cutoff_23) + " " + "wca\n")
    f.write("pair_coeff 6 6 cosine/squared" + " " + str(epsilon) + " " + str(sigma_33) + " " + str(cutoff_33) + " " + "wca\n\n")
    
    f.write("pair_coeff 1 4 cosine/squared" + " " + str(epsilon) + " " + str(sigma_11) + " " + str(cutoff_11) + " " + "wca\n")
    f.write("pair_coeff 1 5 cosine/squared" + " " + str(epsilon) + " " + str(sigma_12) + " " + str(cutoff_12) + " " + "wca\n")
    f.write("pair_coeff 1 6 cosine/squared" + " " + str(epsilon) + " " + str(sigma_13) + " " + str(cutoff_13) + " " + "wca\n")
    f.write("pair_coeff 2 5 cosine/squared" + " " + str(epsilon) + " " + str(sigma_22) + " " + str(cutoff_22) + " " + "wca\n")
    f.write("pair_coeff 2 6 cosine/squared" + " " + str(epsilon) + " " + str(sigma_23) + " " + str(cutoff_23) + " " + "wca\n")
    f.write("pair_coeff 3 6 cosine/squared" + " " + str(epsilon) + " " + str(sigma_33) + " " + str(cutoff_33) + " " + "wca\n\n")
    
    f.write("pair_coeff 2 4 cosine/squared" + " " + str(epsilon) + " " + str(sigma_12) + " " + str(cutoff_12) + " " + "wca\n")
    f.write("pair_coeff 3 4 cosine/squared" + " " + str(epsilon) + " " + str(sigma_13) + " " + str(cutoff_13) + " " + "wca\n")
    f.write("pair_coeff 3 5 cosine/squared" + " " + str(epsilon) + " " + str(sigma_23) + " " + str(cutoff_23) + " " + "wca\n\n")

    # f.write("variable lx equal lx"+ '\n')
    # f.write("variable ly equal ly"+ '\n')
    # f.write("variable lz equal lz"+ '\n')
    # f.write("variable vol equal vol"+ '\n')
    # f.write("#Computes"+ '\n')
    # f.write("compute temp_all all temp" + '\n')
    # f.write("compute temp_mem membrane temp" + '\n')
    # f.write("compute temp_water water temp" + '\n')

    f.write("minimize 1.0e-4 1.0e-6 100 1000 "+'\n')
    f.write("fix langevin all langevin 1.0 1.0 1.0" + ' ' + str(seed) +  ' zero yes'+ '\n')
    f.write("fix nve all nve\n\n")
    
    f.write(f"dump eq all netcdf 1000 eq_strength{force_strength:.1f}_dur{force_duration}.nc xu yu zu\n")    
    #f.write("restart 5000 out.a.restart out.b.restart" + '\n\n')
    
    # f.write("fix f_avetime all ave/time 1 100 100 c_thermo_temp[*] c_thermo_press[*] mode scalar ave one"+ '\n') 
    # f.write("thermo 2000"+ '\n')
    # f.write("thermo_style custom step dt time cpu fmax fnorm temp ke pe ebond eangle epair pxx pyy pzz xlo xhi ylo yhi zlo zhi c_thermo_temp[*] c_thermo_press[*] f_f_avetime[*]"+ '\n\n') 
    
    f.write("run 10000" + '\n\n')
    
    f.write("fix force vesicle_r addforce " + str(-force_strength) + " 0.0 0.0" + '\n')
    f.write("run " + str(force_duration) + '\n')
    f.write("unfix force" + '\n\n')
    
    f.write(f"dump output all netcdf 5000 output_strength{force_strength:.1f}_dur{force_duration}.nc xu yu zu\n") 
    
    f.write("run 10000" + '\n\n')
    f.write("undump eq" + '\n\n')
    f.write("run 1000000" + '\n')

    f.close()

main()    