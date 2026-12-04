#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Marine Heat Wave Utitilies

Utilities/Functions for analysis of Marine Heatwaves in the MESACLIP simulations


List of Functions
-----------------

    MHW Identification
    ------------------------
    arr2da                     : Transform output of [id_extremes_arr] from array into DataArray
    combine_consecutive_events : Merge events based on duration and intensity criteria
    cull_events_byduration     : Remove events shorter than the minimum duration
    get_maxmean                : Get Max/Mean Composites
    get_rolling_threshold      : Compute climatologically varying percentile and tile to original timeseries
    id_extremes_arr            : Identify Events from exceedences of percentile, then merge and get key metrics
    retrieve_event_metrics_arr : Get event metrics given output of [combine_consecutive_events] within [id_extremes_arr]
    
    E-Folding Calculation
    -------------------------
    get_efolding_interp        : Interpolate to get e-folding value
    
    General Helper Functions
    ------------------------
    get_paths                  : Get path to lores/hires CESM simulations on glade, account for ensemble names
    get_nclist_ens             : Get list of NetCDFs for a given simulation (all ensemble members), wrapper for [get_paths]
    pad_nan                    : Add NaN to pad output to the same length, for DataArray creation



[2026.10.13] --> Copied many functions from `GOA_Event_Combine_Testing.ipynb

Created on Wed Aug  5 14:20:35 2026

@author: gliu

"""

import numpy as np
import glob
import xarray as xr
import time



#%% MHW Indentification



def arr2da(metricsout):
    # Convert output of id_extremes_arr into DataArray
    # [2026.09.23] Updated to work with id_first and id_last
    # [2026.11.10] Move nevents to the last position (in line with output order from id_extremes_arr)
    outnames = ['id_max','event_max','duration','event_mean','cumulative_intensity','id_first','id_last','nevents',]
    id_nevents = outnames.index('nevents')
    nevents  = metricsout[id_nevents]
    eventid  = np.arange(nevents)+1
    coords   = dict(eventid=eventid)
    
    nvars = len(outnames)
    dsout = []
    for ii in range(nvars):
        if outnames[ii] ==  "nevents":
            continue
        outvar = metricsout[ii][:nevents]
        if ii == 0:
            outvar = outvar.astype(int)
        da     = xr.DataArray(outvar,coords=coords,dims=coords,name=outnames[ii])
        dsout.append(da)
    dsout = xr.merge(dsout)
    dsout['nevents'] = nevents
    return dsout

def combine_consecutive_events(timeseries,event_indices,positive,tol=1,verbose=True,
                                percentile=None,integration_baseline=None,min_duration=5,return_steps=False,
                                cull_first=False,integrate_sign_only=True):
    """
    Given a timeseries of anomalies and indices of exceendences, merge each into coherent events using a duration tolerance [tol]
    and an optional integrated intensity if the [percentile] is provided.
    
    Rewritten on 11.11.2026, see [Correct_Hobday_Definition.ipynb] for debugging scripts (albeit unorganized)
    
    Parameters
    ----------
    
    timeseries : Array/Numeric [time]
        1-D Timeseries of an anomaly.
    event_indices : Array of int [time]
        Indices of each exceendence.
    positive : BOOL
        Sign of the event (True for Max/Positive, False for Min/Negative)
    tol : Int or Array, optional
        One of several options to merge events if [time to next exceedance] < tol
            - Int              --> Max allowable # of days/months to separate events.
            - Array of Numeric --> Tolerance thresholds for either monthly data (12 values) or daily data (365 values)
        The default is 1 (Int threshold).
    verbose : BOOL, optional 
        True to output verbose comments. The default is True.
    percentile          : Array/Numeric [time], optional
        Percentile values used to identify the exceedances. If supplied, implements integrated intensity criteria. 
        Note that this has only been implemented for positive events. Need to adjust sign for negative check...
        The default is None (i.e. do not apply cumulative intensity criteria).
    integration_baseline : Array/Numeric [time], optional
        Baseline for computed integrated intensity to the next exceedence. Defaults to using the percentile definition.
        Note that the integrated intensity for the current event is always computed relative to the [percentile] baseline
        while the integrated intensity to the next exceedence is computed relative to the [integration_baseline].
    min_duration : Numeric [Int]
        For Hobday definition, minimum duration of events to prompt merging
    return_step : BOOL
        Set to True to return all steps (merged event, consecutive events, exceedances,)
    cull_first : BOOL
        Set to True to remove events shorter than min_duration before merging...
        
    Returns
    -------
    event_combine : Nested list containing indices for each event, 
        List of lists, where each inner list contains the exceedances grouped together for 1 event.
    
    """
    
    # Make some adjustments based on the tolerance
    # Note: Asssumes timeseries has an even number of years or is evenly divisible...
    # Copied from [GOA_Event_Combine_Testing.ipynb] on 2026.10.13
    if type(tol) != int or type(tol) != float: # Tolerance is NOT just 1 value
        use_efolding = True
        if len(tol) == 12: # Monthly E-Folding Tolerance
            # Tolerance Applied by Month
            nyrs     = int(len(timeseries)/12)
            tolcheck = np.tile(np.arange(1,13,1),nyrs)
            if len(timeseries)%12 != 0:
                print("Warning, Timeseries is not evenly divisible by 12, indexing errors may result.")
        elif len(tol) == 365: # Daily E-folding Tolerance
            # Tolerance Applied by Day of Year
            nyrs     = int(len(timeseries)/365)
            tolcheck = np.tile(np.arange(1,366,1),nyrs)
            if len(timeseries)%365 != 0:
                print("Warning, Timeseries is not evenly divisible by 365, indexing errors may result.")
        else:
            print("Invalid size for Tol... must be either a constant or array of 12 (monthly) or 365 (daily)")
    else:
        use_efolding = False
        tolcheck = None
    
    if percentile is not None: # Get Difference from Percentile
        percentile_anom = timeseries - percentile
        if integration_baseline is None:
            if verbose:
                print("Integration Baseline for cumulative intensity calculation not supplied. Using percentile threshold...")
            baseline_anom = percentile_anom
        else:
            baseline_anom   = timeseries - integration_baseline
    
    # Step (1): Loop through and merge Exceedences that are consecutive
    nevents        = len(event_indices)
    if verbose:
        print("----------------------------------------------------------------------------------")
        print("Step 1. Merge Consecutive Events")
    events_merged_consecutive  = []
    time_to_next_exceedance    = []
    event_duration0            = []
    for ii in range(nevents+1): 
        
        # Get the Index of the event
        if ii == (nevents): #Last Loop: Automatically Truncate and Append (Don't Perform Check for the last event)
            events_merged_consecutive.append(merge_array) # This is defined in previous loop
            time_to_next_exceedance.append(dt_since_last_exceedance)
            event_duration0.append(merge_array[-1] - merge_array[0] + 1)
            continue                           
        else:   
            ievent = event_indices[ii].item()
        
        # First Loop: Initialize Event Merge Array and continue
        if ii == 0: 
            prev_id     = ievent
            merge_array = [ievent,]
            continue
        
        # Compute Time Since Last Exceedence
        dt_since_last_exceedance = ievent - prev_id # Change in time between current index and last index
        #print(dt_since_last_exceedance)
        
        if dt_since_last_exceedance == 1: # Consecutive Event, Merge. 
            merge_array.append(ievent)
            
        else: # Otherwise, Break event and start New
            events_merged_consecutive.append(merge_array)
            time_to_next_exceedance.append(dt_since_last_exceedance)
            dur0 = merge_array[-1] - merge_array[0] + 1
            event_duration0.append(dur0)
            if verbose:
                print("\tThe following %i-day event will be merged as dt=%i:" % (dur0,dt_since_last_exceedance))
                print("\t\t%s" % (merge_array))
            merge_array = [ievent,] # Make an array for the next event
        
        prev_id = ievent
        # End First 
    nevents_consecutive = len(events_merged_consecutive)
    if verbose:
        print("Merged %i exceedences to %i consecutive events" % (nevents,nevents_consecutive))
        print("----------------------------------------------------------------------------------")
    
        print("Step 2. Merge events based on separation and duration")
    
    # Step (2): Apply Additional Merging if Criteria is Satisfied (Hobday)
    events_merged = []
    merge_array   = [] # Set to Zero to reset from previous loop
    for ie in range(nevents_consecutive):
        
        # Get Needed Information
        eventids   = events_merged_consecutive[ie] # Current Event Indices
        dt         = time_to_next_exceedance[ie]   # Time to Next Exceedence
        
        # [Optional] Cull event if less than minimum duration
        if (cull_first) and (len(eventids) < min_duration):
            
            # Check if merge-array already exists
            #if "merge_array" in locals():
            # Break previous event if it exists
            if (len(merge_array) != 0): # Dont Append Empty Events
                events_merged.append(merge_array) 
                merge_array = [] #eventids # Re-initialize Merge Array
            
            if verbose:
                print("Removing event %i as duration (%i) < %i" % (ie,len(eventids),min_duration))
            continue
        
        # First Loop, Initialize Merge Array
        if (ie == 0) or (len(merge_array) == 0):
            merge_array = eventids # Make Merge Array and Start Next Loop (no need to break)
            continue 
        
        # # Apply Hobday et al. 2016 Protocol ======================================
        if not use_efolding: # Tolerance is single value, so apply Hobday et al Approach
            if verbose:
                print("Using Hobday Definition for Merging")
            # Get Duration for Hobday Defintion
            dur0       = event_duration0[ie]
            if ie == (nevents_consecutive-1):
                dur1       = 0  # Set to Zero, last loop will not be checked
            else: # Otherwise, Check duration of next event
                dur1       = event_duration0[ie+1]
            
            # Event separated by 2 or less days
            # Subsequent event must be 5 days or longer for merge
            if ie != 0: # Start Checking from the 2nd Event Onwards. 
                if (dt <= tol) and (dur1 >= min_duration) and (dur0 >= min_duration):
                    merge_array = merge_array + eventids
                    if verbose:
                        print("\tMerging event because ( dt (%i) <=%i ) and ( durations of current/next event (%i/%i) >= %i )" % (dt,tol,dur0,dur1,min_duration))
                        print("\t\t%s" % (merge_array))
                else: # Break current event and start new array
                    if verbose:
                        print("\tEvent will not be merged: %s" % merge_array)
                    events_merged.append(merge_array) 
                    merge_array = eventids # Re-initialize Merge Array
            # For Last Loop, automatically append the array...
            if (ie == nevents_consecutive-1): 
                if (cull_first) and (len(merge_array) <= min_duration):
                    continue # Do not Merge if below min duration 
                # Append Last Array 
                if verbose:
                    print("\tAppending Last Event: %s" % merge_array)
                events_merged.append(merge_array)
            continue
        # =========================================================================
        
        # # Apply E-folding and Cumulative Intensity Protocols ======================  
        else: # 
            
            # As with above, start checking from 2nd event onwards, looking back
            if ie != 0: 
                
                id_event_end   = merge_array[-1]        # Get Last Index of current event
                id_next_start  = eventids[0]            # Get First Index of next event
                event_category = tolcheck[id_event_end] # Get Day or month
                tol_in         = tol[event_category-1]  # Get E-Folding Threshold -1 for Python Indexing
                
                dt0            = time_to_next_exceedance[ie-1]   # Check Gap with previous event (looking backwards)
                
                
                
                # Double Check Differences ------------
                manual_dt = id_next_start - id_event_end
                if manual_dt != dt0:
                    if verbose:
                        print("Warning, Manually calculated difference (%i - %i = %i) != saved one (%i)...." % (id_next_start,id_event_end,manual_dt,dt0))
                
                
                # -------------------------------------
                # Apply E-Folding Threshold
                if dt0 <= tol_in: # Time between events is less than e-folding
                    
                    # Implement Cumulative Intensity Criteria ---------------
                    # Compare the cumulative intensity of the current event to that towards the next exceedence
                    # to decide whether or not to crop the event.
                    if percentile is not None:
                        if verbose:
                            print("Cumulative Intensity Criteria will be applied")
                        values_current_event      = percentile_anom[merge_array[0]:(merge_array[-1]+1)] # Get Values for Current Event
                        values_to_next_exceedance = baseline_anom[id_event_end:(id_next_start+1)] # Get values towards next exceedence (relative to integration baseline)
                        
                        
                        # Based on if event is positive or negative, compute the cumulative intensity
                        if integrate_sign_only:
                            if positive: # Positive Event, 
                                id_current   = np.where(values_current_event >= 0)[0]     # Sum positive values for current event
                                id_integrate = np.where(values_to_next_exceedance <= 0)[0] # take negative values below baseline
                            else: # Negative Event, 
                                id_current   = np.where(values_current_event <= 0)[0]     # Sum negative values for current event
                                id_integrate = np.where(values_to_next_exceedance > 0)[0] # take positive values above the baseline
                        else: # Just integrate all values within each window
                            id_current   = np.arange(len(values_current_event)) # Just Take All
                            id_integrate = np.arange(len(values_to_next_exceedance))
                            
                        
                        current_event_integr   = np.nansum(values_current_event[id_current])
                        next_exceedance_integr = np.nansum(values_to_next_exceedance[id_integrate])
                            
                        
                        if verbose:
                            print("\tIntegral of Current Event (%.2f) vs. To Next Exceedence (%.2f) @ i=%i" % (current_event_integr,next_exceedance_integr,id_event_end))
                        
                        
                        # Additional Sign Check if all values were integrated
                        if integrate_sign_only:
                            sign_check = True # Signs are already considered in integration 
                        else:
                            sign_check = False
                            if positive:
                                if next_exceedance_integr < 0: # Values are negative towards next exceedance (MHWs)
                                    sign_check = True
                                    # I.E. for MHWs, if integrated intensity to next exceedance is positive, still merge
                            else:
                                if next_exceedance_integr > 0: # Values are positive towards next exceedance (MCWs)
                                    sign_check = True
                        
                        # Break if it does not satisfy cumulative intensity criteria
                        if (np.abs(next_exceedance_integr) > np.abs(current_event_integr)) and sign_check: # Break Event
                            if verbose:
                                print("\tAbsolute Value of Next Exceedance Integral > Current Event @ i=%i, splitting..." % (id_event_end))
                                print("\tEvent will not be merged: %s" % merge_array)
                            events_merged.append(merge_array) 
                            merge_array = eventids # Re-initialize Merge Array
                        
                        else:
                            #Merge as it satisfies the Cumulative Threshold
                            merge_array = merge_array + eventids
                            if verbose:
                                print("\tAbsolute Value of Next Exceedance Integral < Current Event @ i=%i, Merging..." % (id_event_end))
                    # End Cumulative Threshold   
                    # ------------------------------------------------------------
                    else:
                        # Otherwise, Merge Event as it satisfies the E-Folding Criteria
                        merge_array = merge_array + eventids
                        if verbose:
                            print("\tMerging event @ i=%i because ( dt (%i) <=%.2f )" % (id_event_end,dt0,tol_in))
                            #print("\t\t%s" % (merge_array))
                    
                else: # Break Event if it does not satisfy E-Folding Criteria
                    if verbose:
                        print("\tEvent @i=%i will not be merged (dt (%i) > %.2f)" % (id_event_end,dt0,tol_in))
                    events_merged.append(merge_array) 
                    merge_array = eventids # Re-initialize Merge Array
                # End Check Loop
                
            if (ie == nevents_consecutive-1): 
                if (cull_first) and (len(merge_array) <= min_duration):
                    continue # Do not Merge if below min duration 
                # Append Last Array
                if verbose:
                    print("\tAppending Last Event: %s" % merge_array)
                events_merged.append(merge_array)
            continue # End Tol_Check/Efolding Loop
        # =========================================================================
        
    
    nevents_merged      = len(events_merged)
    if verbose:
        print("Event Count after merge %i --> %i" % (nevents_consecutive,nevents_merged))
        print("----------------------------------------------------------------------------------")
    if return_steps:
        return events_merged,events_merged_consecutive,event_indices
    return events_merged


def combine_consecutive_events_old(timeseries,event_indices,positive,tol=1,verbose=True,
                               percentile=None,integration_baseline=None,integrate_sign_only=True):
    """
    Given a timeseries of anomalies and indices of exceendences, merge each into coherent events using a duration tolerance [tol]
    and an optional integrated intensity if the [percentile] is provided.
    
    Update 2026.11.11 --> added _old as I have updated/corrected the hobday definition and fixed reference to tolerance threshold
    (need to take index for last event)
    
    Parameters
    ----------
    timeseries : Array/Numeric [time]
        1-D Timeseries of an anomaly.
    event_indices : Array of int [time]
        Indices of each exceendence.
    positive : BOOL
        Sign of the event (True for Max/Positive, False for Min/Negative)
    tol : Int or Array, optional
        One of several options to merge events if [time to next exceedance] < tol
            - Int              --> Max allowable # of days/months to separate events.
            - Array of Numeric --> Tolerance thresholds for either monthly data (12 values) or daily data (365 values)
        The default is 1 (Int threshold).
    verbose : BOOL, optional 
        True to output verbose comments. The default is True.
    percentile          : Array/Numeric [time], optional
        Percentile values used to identify the exceedances. If supplied, implements integrated intensity criteria. 
        Note that this has only been implemented for positive events. Need to adjust sign for negative check...
        The default is None (i.e. do not apply cumulative intensity criteria).
    integration_baseline : Array/Numeric [time], optional
        Baseline for computed integrated intensity to the next exceedence. Defaults to using the percentile definition.
        Note that the integrated intensity for the current event is always computed relative to the [percentile] baseline
        while the integrated intensity to the next exceedence is computed relative to the [integration_baseline].
        
    integrate_sign_only : BOOL
        True (default) --> Integrate only (positive values for current event) and (negative values to next exceedance), flip for MCWs
        False          --> Integrate all values for current / to next exceedance regardless of sign
    
    Returns
    -------
    event_combine : Nested list containing indices for each event, 
        List of lists, where each inner list contains the exceedances grouped together for 1 event.
    
    """
    # Make some adjustments based on the tolerance
    # Note: Asssumes timeseries has an even number of years or is evenly divisible...
    # Copied from [GOA_Event_Combine_Testing.ipynb] on 2026.10.13
    if type(tol) != int or type(tol) != float: # Tolerance is NOT just 1 value
        use_efolding = True
        if len(tol) == 12: # Monthly E-Folding Tolerance
            # Tolerance Applied by Month
            nyrs     = int(len(timeseries)/12)
            tolcheck = np.tile(np.arange(1,13,1),nyrs)
            if len(timeseries)%12 != 0:
                print("Warning, Timeseries is not evenly divisible by 12, indexing errors may result.")
        elif len(tol) == 365: # Daily E-folding Tolerance
            # Tolerance Applied by Day of Year
            nyrs     = int(len(timeseries)/365)
            tolcheck = np.tile(np.arange(1,366,1),nyrs)
            if len(timeseries)%365 != 0:
                print("Warning, Timeseries is not evenly divisible by 365, indexing errors may result.")
        else:
            print("Invalid size for Tol... must be either a constant or array of 12 (monthly) or 365 (doy)")
    else:
        use_efolding = False
        tolcheck = None
    
    if percentile is not None: # Get Difference from Percentile
        percentile_anom = timeseries - percentile
        if integration_baseline is None:
            if verbose:
                print("Integration Baseline for cumulative intensity calculation not supplied. Using percentile threshold...")
            baseline_anom = percentile_anom
        else:
            baseline_anom   = timeseries - integration_baseline
    
    # Given a tolerance level, merge consecutive events
    # Separate into discrete events
    # Copied from combine_events from enso event id
    nevents        = len(event_indices)
    if verbose:
        print("Original Starting Count: %i Events" % nevents)
        if not use_efolding:
            print("\tCombining Events <= [%i] timesteps apart" % tol)
    
    # Looping through events
    event_combine = []
    for ii in range(nevents+1): 
        
        if ii == (nevents): # Don't Perform Check for the last event
            # if verbose:
            #     print("Merging last event: %s" % event_merge)
            event_combine.append(event_merge) # This is defined later
            continue
        
        # Get the Index of the event
        ievent = event_indices[ii].item()
        
        if ii == 0: # Start Array with event to calculate Distances
            prev_id     = ievent
            event_merge = [ievent,]
            continue

        if tolcheck is None: # Tolerance is just a single value
            tol_in = tol
        else: # Tolerance is an Array (day of year, or month)
            
            event_category = tolcheck[prev_id] # Check day or month of event
            tol_in         = tol[event_category-1]    # -1 for Python Indexing

        
        dt_since_last_exceedence = ievent - prev_id # Change in time between current index and last index
        
        if (dt_since_last_exceedence <= tol_in) and (len(event_combine) != 0): # Consecutive Event
            
            # Implement Cumulative Intensity Threshold
            # Compare the cumulative intensity of the current event to that towards the next exceedence
            # to decide whether or not to crop the event.
            if percentile is not None:
                
                
                values_current_event          = percentile_anom[event_merge[0]:(event_merge[-1]+1)] # Get Values for Current Event
                values_to_next_exceedance     = baseline_anom[event_merge[-1]:(ievent+1)] # Get values towards next exceedence (relative to integration baseline)
                
                # Based on if event is positive or negative, compute the cumulative intensity
                if integrate_sign_only:
                    if positive: # Positive Event, 
                        id_current   = np.where(values_current_event >= 0)[0]     # Sum positive values for current event
                        id_integrate = np.where(values_to_next_exceedance <= 0)[0] # take negative values below baseline
                    else: # Negative Event, 
                        id_current   = np.where(values_current_event <= 0)[0]     # Sum negative values for current event
                        id_integrate = np.where(values_to_next_exceedance > 0)[0] # take positive values above the baseline
                else: # Just integrate all values within each window
                    id_current   = np.arange(len(values_current_event)) # Just Take All
                    id_integrate = np.arange(len(values_to_next_exceedance))
                
                current_event_integr   = np.nansum(values_current_event[id_current])
                next_exceedance_integr = np.nansum(values_to_next_exceedance[id_integrate])
                
                if verbose:
                    print("Integral of Current Event (%.2f) vs. To Next Exceedence (%.2f)" % (current_event_integr,next_exceedance_integr))
                
                # Additional Sign Check if all values were integrated
                if integrate_sign_only:
                    sign_check = True # Signs are already considered in integration 
                else:
                    sign_check = False
                    if positive:
                        if next_exceedance_integr < 0: # Values are negative towards next exceedance (MHWs)
                            sign_check = True
                            # I.E. for MHWs, if integrated intensity to next exceedance is positive, still merge
                    else:
                        if next_exceedance_integr > 0: # Values are positive towards next exceedance (MCWs)
                            sign_check = True
                
                
                if (np.abs(next_exceedance_integr) > np.abs(current_event_integr)) and sign_check: # Break Event
                    if verbose:
                        print("\tAbsolute Value of Next Exceedance Integral > Current Event, splitting...")
                    event_combine.append(event_merge) # End the previous Event and start anew
                    event_merge = [ievent,] # Start a new event
                    continue
            
            # Otherwise, Merge the Event
            event_merge.append(ievent)
            
            # End Cumulative Intensity Threshold  =========================================
            
        else: # Otherwise, just add event and merge
            event_combine.append(event_merge)
            event_merge = [ievent,] # Make a new one
            # if verbose:
            #     print("Making new event sequence at %i" % (ievent))
        
        prev_id = ievent
    nevents_combined = len(event_combine)
    if verbose:
        print("\tCulled to %i events!" % nevents_combined)
    return event_combine

def cull_events_byduration(dsin,min_duration=5):
    
    ds = dsin.copy()
    
    print("Dropping events less than %i days" % min_duration)
    id_above      = np.where(ds.duration >= min_duration)[0]

    nevents     = ds.nevents.data.item()
    nevents_new = len(id_above)
    print("%i of %i events (%.2f %%) are >= duration (%s days)" % (nevents_new,
                                                                       nevents,
                                                                     nevents_new/nevents*100,
                                                                       min_duration))
    ds = ds.isel(eventid=id_above)
    ds['nevents'] = nevents_new
    return ds

def get_efolding_interp(acfin,smooth=0,value=None):
    if np.any(np.isnan(acfin)):
        return np.nan
    if smooth > 0:
        acfin = movmean(acfin,smooth)
    
    if value is None: # Default to E-folding
        efoldcorr = 1/np.exp(1)
    else:
        efoldcorr = value
    try:
        iafter  = np.where(acfin<efoldcorr)[0][0]
        ibefore = iafter-1
        xget    = np.interp(efoldcorr,[acfin[iafter],acfin[ibefore]],[iafter,ibefore])
    except:
        # Does not go below this value..
        xget    = len(acfin)
    ##plt.plot([acfin[ibefore],acfin[iafter]],[ibefore,iafter]),plt.plot(efoldcorr,xget,marker="x"),ibefore,xget
    return xget

def get_max_mean(ds,dstime,sign='positive',min_duration=1,countevents=True,below_min=False):
    # Composite information across events
    # *Note: might need to check functionality of sign and the countevents option...
    # Update [2026.11.12] Add ability to composite values below the minimum
    # Update [2026.09.11] Add Cumulative Intensity

    
    if (min_duration > 1):
        if (below_min is False): # Set values shorter than min duration to NaN
            #print("Dropping events less than %i days" % min_duration)
            print("Making composites for events >= %i days" % min_duration)
            ds            = xr.where(ds.duration <= min_duration,np.nan,ds)
        else: # Isolate just the shorter events
            print("Making composites for events <  %i days" % min_duration)
            ds            = xr.where(ds.duration > min_duration,np.nan,ds)
        # Recount the Frequency
        frequency  = xr.where(~np.isnan(ds.duration),1,np.nan)
        frequency  = frequency.sum('eventid').rename('frequency')
        frequency  =  xr.where(frequency == 0.,np.nan,frequency)
        
    else:
        frequency     = ds.nevents.rename('frequency')

    
    # Get Max and Mean for Key Variables (intensity, duration, frequency)
    mean_intensity = ds.event_mean.mean('eventid').rename('mean_intensity')
    max_intensity  = ds.event_max.mean('eventid').rename('max_intensity')


    # Composite Cumulative Intensity (take mean across all events)
    mean_cumulative_intensity = ds.cumulative_intensity.mean('eventid')
    
    mean_duration = ds.duration.mean('eventid').rename('mean_duration')
    max_duration  = ds.duration.max('eventid').rename('max_duration')

    dslist = [mean_intensity,max_intensity,mean_duration,max_duration,frequency,mean_cumulative_intensity]
    # Also Calculate the Annual Frequency
    if countevents:
        count_by_year = count_events_byyear(ds.id_max,dstime).mean('year').rename('count_by_year')
        dslist = dslist + [count_by_year,]
        return xr.merge([mean_intensity,max_intensity,mean_duration,max_duration,frequency,count_by_year])
    return xr.merge(dslist)

def get_rolling_threshold(timeseries,quantiles=[0.10,0.90],monthly=True):
    "Compute climatologically-varying percentile threshold and tile to original timeseries"
    
    if monthly: # Compute Quantiles Grouping by Month
        thres_bymon = timeseries.groupby('time.month').quantile(quantiles,dim='time')
    else:       # Compute Quantiles Grouping by Day of Year
        thres_bymon = timeseries.groupby('time.dayofyear').quantile(quantiles,dim='time')
    thresholds = []
    nq         = len(quantiles)
    for qq in range(nq):
        thres_in = thres_bymon.isel(quantile=qq)
        if monthly:
            thres = xr.ones_like(timeseries).groupby('time.month') * thres_in
        else:
            thres = xr.ones_like(timeseries).groupby('time.dayofyear') * thres_in
        thres = thres.drop_vars('quantile')
        thresholds.append(thres)
    
    thresholds = xr.concat(thresholds,dim='quantile')
    thresholds['quantile'] = quantiles
    return thresholds

def id_extremes_arr(timeseries,thres,positive,eventid_max=None,tol=1,
                    verbose=False,tname='max',
                    cumulative_intensity_criterion=None,
                    integration_baseline=None,cull_first=False,min_duration=5,integrate_sign_only=True):
    # # [2026.09.23] Updated output work with id_first and id_last
    # # [2026.09.24] Added event cumulative intensity as output
    # # [2026.10.12] Added option to apply cumulative_intensity_criterion
    # # [2026.11.04] Added option to directly supply baseline via [cumulative_intensity_criterion] to calculate cumulative intensity
    # # [2026.11.10] Modified to apply different [integration_baseline] for cumulative intensity calculations
    # # [2026.11.25] Added additional toggle [integrate_sign_only] to integrate only values of particular sign for cumulative intensity
    if eventid_max is None:
        eventid_max = int(len(timeseries)*0.25)
        # Note that this triggers error with pad_nan if max # of events > eventid_max
    
    # If NaN, just Continue
    if np.any(np.isnan(timeseries)):
        #print("Skipping NaN")
        dummy=np.zeros(eventid_max) * np.nan
        #output = *[dummy,]*5
        return dummy,dummy,dummy,dummy,dummy,dummy,dummy,0
    
    # Use Thresholds to find Events 
    if positive == True:
        event_indices = np.where(timeseries > thres)[0]
    
    else:
        event_indices = np.where(timeseries < thres)[0]
    
    nevents         = len(event_indices)
    # if verbose:
    #     print("Identified %i Events" % nevents)

    if cumulative_intensity_criterion is not None:
        if verbose:
            print("Using Integrated Threshold...")
        event_combine   = combine_consecutive_events(timeseries,event_indices,positive,tol=tol,verbose=verbose,
                                                     percentile=cumulative_intensity_criterion,
                                                     integration_baseline=integration_baseline,
                                                     cull_first=cull_first,min_duration=min_duration,integrate_sign_only=integrate_sign_only)
    else:
        event_combine   = combine_consecutive_events(timeseries,event_indices,positive,tol=tol,verbose=verbose,
                                                     cull_first=cull_first,min_duration=min_duration
                                                     )
    metrics_out     = retrieve_event_metrics_arr(event_combine,timeseries,tname=tname)
    
    # For Output Variables, Pad with NaN #Enter the Amount
    nevents         = len(metrics_out[0])
    metrics_out     = [pad_nan(arr,eventid_max) for arr in metrics_out]
    
    id_out,values_out,duration,event_mean,event_std,event_cumu,id_first,id_last = metrics_out
    
    return id_out,values_out,duration,event_mean,event_cumu,id_first,id_last,nevents

def retrieve_event_metrics_arr(event_combine,timeseries,tname='max'):
    """
    Processes merged events and calculates basic statistics (max, min, mean, stdev, duration, cumulative sum)
    
    Inputs
        event_combine : list of lists, where each element is an event and each inner list contains the indices corresponding to the event
        timeseries    : xr.DataArray , timeseries containing values

    Returns
        xr.DataSet Containing Time, Indices, and Summary Stats for each event, numbered by eventid.
    
    Updates ---
    [2026.09.23] - Updated to directly output id_first and id_last
    [2026.10.07] - Change Duration to be id_last - id_first, rather than length of event loop...
    
    See `develop_MHW_id_code.ipynb` for debgging script

    """
    # Given a list of lists containing indices of combined events 
    nevents_combined = len(event_combine)
    
    # Part (1): Perform A Loop through Events =================================
    # Event Timing
    duration      = np.zeros((nevents_combined)) * np.nan
    
    # Indexing
    id_center     = duration.copy()
    id_first      = duration.copy()
    id_last       = duration.copy()
    id_max        = duration.copy()
    id_min        = duration.copy()
    
    # Event Stats
    event_mean    = duration.copy()
    event_std     = duration.copy()
    event_cumu    = duration.copy()
    for ie in range(nevents_combined):
        
        eventid_loop    = event_combine[ie]
        eventid_indices = np.arange(eventid_loop[0],eventid_loop[-1]+1) # [First, Last]
        
        # Get Variables  ------------------------------------------------
        intensities    = timeseries[eventid_indices] #eventid_loop]
        nconsecutive   = len(eventid_indices) #len(eventid_loop)
        
        # Record Some Metrics -------------------------------------------
        # Determine Some Indices for Metrics
        # Index within event chunk
        idmax            = np.argmax(np.abs(intensities))
        idmin            = np.argmin(np.abs(intensities))
        idfirst          = 0 #eventid_loop[0]
        idlast           = -1 #eventid_loop[-1]
        idcenter         = nconsecutive // 2 # Middle is just divided by 2
        if not nconsecutive & 0x1: # If Evenn, shift earlier
            idcenter     = idcenter - 1
        
        # Index from full timeseries
        id_center[ie]    = eventid_indices[idcenter]
        id_first[ie]     = eventid_indices[idfirst]
        id_last[ie]      = eventid_indices[idlast]
        id_max[ie]       = eventid_indices[idmax]
        id_min[ie]       = eventid_indices[idmin]
        
        # Timing (Note this saves to unreadable number...)
        duration[ie]     = eventid_loop[idlast] - eventid_loop[idfirst] + 1 # Add 1 for inclusive boundary # Duration (Note assumes regular spacing...)
        
        # Statistics
        event_mean[ie]   = np.nanstd(intensities) # Mean
        event_std[ie]    = np.nanstd(intensities) # Standard Deviation
        event_cumu[ie]   = np.nansum(intensities) # Cumulative Values

    if tname == "max":
        id_out = id_max
    elif tname == "min":
        id_out = id_min
    elif tname == "center":
        id_out = id_center
    elif tname == "start":
        id_out = id_first
    elif tname == "end":
        id_out = id_last
    values_out = [timeseries[dd.astype(int)] for dd in id_out]
    #group2           = [duration,event_mean,event_std,event_cumu]
    
    return id_out,values_out,duration,event_mean,event_std,event_cumu,id_first,id_last

#%% General Helper Functions

# Copied Path functions from crop_TP_MESACLIP
def get_paths(expname,ens,freq="month_1",scenario="BHIST",regrid=True,realm='atm'):
    # Need to add scenario to the data       
    # First get the path to the data
    # Scenarios Supported" BHIST, BRCP85
    # Copied from merge_anom_detrend_ncremap on 2026.08.05
    if expname == "hires": # Hi-Res Runs in Campaign
        dpath = "/glade/campaign/collections/cmip/CMIP6/CESM-HR/RDA/%s" % scenario
        gridname="ne120_t12"
    elif expname == "lores":
        gridname="ne30_g16"
        if ens <= 10:  # First 10 Ens Lo-Res
            dpath = "/glade/campaign/collections/cmip/CMIP6/CESM-HR/RDA/lowres/%s" % scenario
        else:   # Ens 11-40 by Cuong
            dpath = "/glade/campaign/cgd/cas/scsan/CESMLR_New_Run"
    else:
        print("expname must be [hires] or [lores]")
    
    
    if regrid: # Set path to data regridded by ncremap
        dpath = "/glade/derecho/scratch/glennliu/MESACLIP/regridded"
    
    # Next, get the experiment string (based on scenario)
    if scenario == "BHIST":
        if ens == 1:
            ystr = "cesm-ihesp-sehires38-1850-2005"
        else: 
            # Hi-Res Has Specific Numbers
            if expname == 'hires':
                if (ens > 1) and (ens < 4): # 2-3
                    ystr = "cesm-ihesp-hires1.0.30-1920-2005"
                elif (ens >= 4) and (ens < 6): # 4-5
                    ystr = "cesm-ihesp-hires1.0.44-1920-2005"
                elif ens == 6: # 6
                    ystr = "cesm-ihesp-hires1.0.45-1920-2005"
                elif (ens > 6) or (ens < 11): # 6-10
                    ystr = "cesm-ihesp-hires1.0.46-1920-2005"
                else:
                    print("Warning! ens not recognized. For Hi Res. Ens is between 1 and 10")  
            elif expname == 'lores':  # Lo-Res is either 42 or 46 ====================
                if ens <= 10:
                    ystr = "cesm-ihesp-hires1.0.42-1920-2005"
                else:
                    ystr = "cesm-ihesp-hires1.0.46-1920-2005"
        
        # Now Combine
        if regrid:
            exppath = "%s/b.e13.BHISTC5.%s.%s.%03i/%s/%s/" % (dpath,gridname,ystr,ens,realm,freq)
        else:
            exppath = "%s/b.e13.BHISTC5.%s.%s.%03i/%s/proc/tseries/%s" % (dpath,gridname,ystr,ens,realm,freq)
    elif scenario == "BRCP85":
        if ens == 1:
            ystr = "cesm-ihesp-sehires38-2006-2100"
        else:
            if expname == 'hires':
                if ens == 2:   # (Ens 2)
                    ystr = "cesm-ihesp-hires1.0.30-2006-2100"
                elif ens == 3: # (Ens 3)
                    ystr = "cesm-ihesp-hires1.0.31-2006-2100"
                elif (ens >= 4) and (ens < 6): # (Ens 4-5)
                    ystr = "cesm-ihesp-hires1.0.44-2006-2100"
                else:          # (Ens 6-10)
                    ystr = "cesm-ihesp-hires1.0.46-2006-2100"
            elif expname == "lores":
                if ens <= 10: # (Ens 1-10) on gdex
                    ystr = "cesm-ihesp-hires1.0.42-2006-2100"
                else:
                    ystr = "cesm-ihesp-hires1.0.46-2006-2100"
        # Now Combine
        if regrid:
            exppath = "%s/b.e13.BRCP85C5.%s.%s.%03i/%s/%s/" % (dpath,gridname,ystr,ens,realm,freq)
        else:
            exppath = "%s/b.e13.BRCP85C5.%s.%s.%03i/%s/proc/tseries/%s" % (dpath,gridname,ystr,ens,realm,freq)
    return exppath


def get_nclist_ens(expname,vname,freq,scenario,realm='atm',regrid=False,debug=False):
    # Convenience Function to get all NetCDFs
    # Needs to be updated once permissions are changed for Lo_Res Run
    # Copied from merge_anom_detrend_ncremap on 2026.08.05
    if expname == "hires":
        ensall = np.arange(1,11,1)
    else:
        ensall = np.arange(23,41,1) # np.arange(1,41,1)#
    
    ncall = []
    print("Searching for NetCDFs for %s" % expname)
    for ens in ensall:
        datpath  = get_paths(expname,ens,freq=freq,scenario=scenario,realm=realm,regrid=regrid)
        #print(datpath)
        ncsearch = "%s/*%s*.%s.*.nc" % (datpath,scenario,vname)
        if debug:
            print(ncsearch)
        nclist   = glob.glob(ncsearch)
        nclist.sort()
        nfiles   = len(nclist)
        print("\tFound %2i files for ens %03i..." % (nfiles,ens))
        #print(nclist)
        ncall.append(nclist)
    return ncall,ensall

def pad_nan(indata,nmax):
    ndata = len(indata)
    if ndata > nmax:
        print("Warning: # of identified events (%i) exceeds that of the maximum pad (%i). Please set nmax manually." % (ndata,nmax))
    return np.pad(indata,(0,nmax-ndata),'constant',constant_values=np.nan)

# Apply as xarray array
def count_events_byyear(dsin,dstime,ystart=None,yend=None):
    # Took 11.3 sec (compared to 911.58 sec)      
    # dstime = xr.DataArray(dstime,coords=dict(time=dstime),
    #                       dims=dict(time=dstime))
    
    if ystart is None:
        ystart = dstime[0].year
    if yend is None:
        yend   = dstime[-1].year
    years  = np.arange(ystart,yend+1)
    funcinb = lambda a,b: calc_annual_freq_np(a,b,ystart,yend)
    
    st = time.time()
    count_out = xr.apply_ufunc(
        funcinb,
        dsin,
        dstime, 
        input_core_dims=[['eventid'],['time']],
        output_core_dims=[['year']],
        vectorize=True
        )
    print("Counted events in %.2fs" % (time.time()-st))
    return count_out

def calc_annual_freq_np(eventid,dstime,ystart=np.nan,yend=np.nan,verbose=False):
    # First Detect Year
    if np.isnan(ystart):# is None:
        ystart = dstime[0].year
    if np.isnan(yend):#yend is None:
        yend   = dstime[-1].year
    years = np.arange(ystart,yend+1)
    
    # Cull NaNs from Events
    eventid     = eventid[~np.isnan(eventid)].astype(int)
    if len(eventid) == 0:
        #print("NaN Point Dected")
        return np.nan * np.ones(len(years))
    
    # Then get times, years, counts
    event_times      = dstime[eventid]
    event_times_year = [tt.year for tt in event_times]
    ybins,ycounts    = np.unique(event_times_year,return_counts=True)
    
    # Looping by year, retrieve count or replace with zero
    count = np.zeros(len(years))  # [years]
    for yy in range(len(years)):
        year = years[yy]
        try:
            iyear     = list(ybins).index(year)
            count[yy] = ycounts[iyear]
        except:
            if verbose:
                print("No Count found for year %s" % year)
            continue
    return count


def movmean(timeseries,N):
    # Calculate moving/running mean across N values
    # Copied from Proc
    return np.convolve(timeseries,np.ones(N)/N,mode='same')


