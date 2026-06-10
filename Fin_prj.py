import streamlit as st #Streamlit for user interface
import ee #For connecting code earth engine with python 
import datetime
import joblib
import sklearn
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go


st.markdown("""
    <style>
        .stApp { background-color: black; color: white; }

        /* Fix input labels visibility */
        label { color: white !important; }

        /* Fix button text color */
        .stButton > button { color: black !important; border: 1px solid white !important; }

        /* Fix number input text */
        input { color: black !important; }
        
    </style>
""", unsafe_allow_html=True)


#Inititalizing the session state as not connected so that the we can connect it when 
if "connected" not in st.session_state:
    st.session_state.connected=False

if "data_sub" not in st.session_state:
    st.session_state.data_sub=False

if "calc" not in st.session_state:
    st.session_state.calc=False

if not st.session_state.connected :
    st.subheader("Waiting for the :red[code engine to connect]....")
    # Initializing and Authenticating with code earth engine
    ee.Authenticate()
    try:
        ee.Initialize(project='stoked-droplet-458317-n1')
        st.session_state.connected=True
        st.rerun()
    except Exception as e:
        st.error("Your connection to code earth engine has been interrupted")


else:
    ld_model=joblib.load("Custom_made_randForr2.pkl")
    st.title("Landslide Probabil:red[ity Calculator]")
    st.subheader("-----------------Please enter the :red[location details-----------------]")
    st.text("\n")
    lat=st.number_input("Enter the Latitude(for South use - sign) : ")
    lon=st.number_input("Enter the Longitude(for West use - sign) : ")
    
    buff_rad=2000

    if st.button("Submit Values"):
        st.session_state.data_sub=True


if st.session_state.data_sub==True:

    # ADDED: A loading spinner so the user knows it hasn't frozen
    with st.spinner('Calculating Earth Engine data... This may take up to 30 seconds.'):
        try:
            # 1. Date and Geometry Setup
            today = datetime.date.today()
            end_date = today.strftime('%Y-%m-%d')
            start_date = (today - datetime.timedelta(days=70)).strftime('%Y-%m-%d')

            aoi = ee.Geometry.Point([lon, lat]).buffer(buff_rad)

            mean_red = ee.Reducer.mean()
            max_red = ee.Reducer.max()
            var_red = ee.Reducer.variance()

            #Google map

            def ee_t_url(ee_o,vis_p):
                m_id_d = ee.Image(ee_o).getMapId(vis_p)
                return m_id_d['tile_fetcher'].url_format
            m = folium.Map(location=[lat, lon], zoom_start = 12, tiles=None)

            #Adding google hybrid map as base map
            folium.TileLayer(
                tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
                attr="Google",
                name="Google Hybrid Maps",
                overlay=False,
                control=True
            ).add_to(m)

            outl=ee.Image().paint(aoi, 0, 3)
            eetu=ee_t_url(outl, {'palette': 'red'})

            folium.TileLayer(
                tiles=eetu,
                attr="Google Earth Engine",
                name="Buffered AOI",
                overlay=True,
                control=True
            ).add_to(m)

            folium.Marker([lat, lon], popup="Center Point").add_to(m)

            st_folium(m, width=1100, height=600)
                    
            # 3. Sentinel-1 Radar Filtering
            s1_base = (ee.ImageCollection('COPERNICUS/S1_GRD')
                .filterBounds(aoi)
                .filterDate(start_date, end_date)
                .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
                .filter(ee.Filter.eq('instrumentMode', 'IW'))
                .select('VV'))
                    
                    
            s1_desc = s1_base.filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'))
            s1_asc = s1_base.filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING'))

            count_d = s1_desc.size()
            count_a = s1_asc.size()

            fin_coll = ee.ImageCollection(
                ee.Algorithms.If(
                    count_d.gte(count_a).And(count_d.gt(0)),
                    s1_desc,
                    s1_asc
                )
            )

            # 4. Calculate Backscatter Delta safely
            # CHANGED: Replaced the long string with 'None' if it fails, easier for Python to read
            scatter_stat = ee.Algorithms.If(
                fin_coll.size().gt(0),
                fin_coll.max().subtract(fin_coll.min()).rename('Backscatter_Delta').reduceRegion(
                    reducer=mean_red,
                    geometry=aoi,
                    scale=10,
                    maxPixels=1e9
                ).get('Backscatter_Delta'),
                None 
            )

            # 5. Coherence Score
            coh_set = ee.ImageCollection('Earth_Big_Data/GLOBAL_SEASONAL_S1/V2019/COHERENCE')
            coh_img = coh_set.select('summer_vv_COH12').mosaic().rename('Coherence')

            coh_stat = coh_img.reduceRegion(
                reducer=mean_red,
                geometry=aoi,
                scale=92.7,
                maxPixels=1e9
            ).get('Coherence')


            #6. NDVI value
            def mask_s2_clouds(image):
                qa = image.select('QA60')
                cloud_bit_mask = 1 << 10
                cirrus_bit_mask = 1 << 11
                mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
                return image.updateMask(mask)

            s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                    .filterBounds(aoi)
                    .filterDate(start_date, end_date)
                    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80))
                    .map(mask_s2_clouds))

            ndvi_stat = ee.Algorithms.If(
                s2.size().gt(0),
                s2.map(lambda img: img.normalizedDifference(['B8', 'B4']).rename('NDVI')).mean().reduceRegion(
                    reducer=mean_red,
                    geometry=aoi,
                    scale=10,
                    maxPixels=1e9
                ).get('NDVI'),
                None 
            )

            #7. Slope Values
            slope = (ee.ImageCollection('COPERNICUS/DEM/GLO30')
                .select('DEM')
                .map(lambda img: ee.Terrain.slope(img))
                .mosaic()
                .rename('Slope'))

            comb_red = mean_red.combine(reducer2=max_red, sharedInputs=True).combine(reducer2=var_red, sharedInputs=True)

            slope_stats = slope.reduceRegion(
                reducer=comb_red,
                geometry=aoi,
                scale=30,
                maxPixels=1e9
            )

            # 8. TRIGGER SERVER MATH AND DISPLAY RESULTS
            # Pull the numbers from Google's servers
            val_1 = scatter_stat.getInfo()
            val_2 = coh_stat.getInfo()
            val_3 = ndvi_stat.getInfo()
            val_4 = slope_stats.get('Slope_mean').getInfo()
            val_5 = slope_stats.get('Slope_max').getInfo()
            val_6 = slope_stats.get('Slope_variance').getInfo()

            # Display logic: Only show metric if data exists
            if val_1 is not None:
                st.metric(label="Temporal Backscatter Delta (VV, dB)", value=f"{val_1:.4f}")
            else:
                st.warning("⚠️ No valid Sentinel-1 radar tracks found (You might be in the ocean or terrain is too steep).")

            if val_2 is not None:
                st.metric(label="Coherence Score (Proxy baseline):", value=f"{val_2:.4f}")
            else:
                st.warning("⚠️ No Coherence baseline found for this location.")

            if val_3 is not None:
                st.metric(label="Average NDVI", value=f"{val_3:.4f}")
            else:
                st.warning("⚠️ No NDVI found for this location.")

            if val_4 is not None:
                st.metric(label="Average Steepness", value=f"{val_4:.4f}")
            else:
                st.warning("⚠️ No Average Steepness found for this location.")

            if val_5 is not None:
                st.metric(label="Maximum Steepness", value=f"{val_5:.4f}")
            else:
                st.warning("⚠️ No Maximum Steepness found for this location.")

            if val_6 is not None:
                st.metric(label="Slope Variance", value=f"{val_6:.4f}")
            else:
                st.warning("⚠️ No Slope Variance found for this location.")
                
            
            
            if st.button(":green[Prediction]"):
                st.session_state.calc=True
                

            
            
                
        # CHANGED: Now catches the specific error and prints it to the screen so you can debug!
        except Exception as e:
            st.error("**Calculation Failed. Please Check the Latitudes and Longitudes.**")
            st.exception(e) # This line prints the actual Python/GEE error on your app

if st.session_state.calc==True:
    

    trig = st.selectbox("Select a trigger: ",['Rainfall','Earthquake','Both'])
    if trig == 'Rainfall':
        tot_accr = st.number_input("Enter Total Accumulated Rainfall (in mm for 30 Days): ")
        mean_rf = tot_accr/30
        max_rf = st.number_input("Enter Maximum Rainfall in a day (in mm out of 30 Days): ")
        e_mag = 0
        dist_e = 0
        e_f = e_mag/(dist_e+1)

        if st.button(":blue[Calculate]"):
            with st.spinner('Calculating Probability'):
                data = [[val_1,val_2,val_3,val_4,val_5,val_6,tot_accr,mean_rf,max_rf,e_mag,dist_e,e_f]]
                pred=ld_model.predict_proba(data)
                prob_1=(pred[:, 1]*100)[0]
                anti_prob_1=100-prob_1
                st.metric(label="Prediction", value=f"{prob_1}% ")
                fig=go.Figure(go.Pie(values=[anti_prob_1,prob_1], hole=0.7,marker_colors=["#E8EAED","#4F8EF7"], textinfo="none"))
                fig.add_annotation(text=f"{prob_1:.2f}%", font=dict(size=28, color="black"), showarrow=False)
                st.plotly_chart(fig)

                if st.button(":red[Cancel]"):
                        st.session_state.data_sub=False
                        st.session_state.calc=False
                        st.rerun()   
            
        
                    
    elif trig == 'Earthquake':
        tot_accr = 0
        mean_rf = 0
        max_rf = 0
        e_mag = st.number_input("Enter Earthquake Magnitude (MW):")
        dist_e = st.number_input("Enter Distance from epicenter (in km) :")
        e_f = e_mag/(dist_e+1)
        col1,col2=st.columns(2)
        
        if st.button(":blue[Calculate]"):
            with st.spinner('Calculating Probability'):
                data = [[val_1,val_2,val_3,val_4,val_5,val_6,tot_accr,mean_rf,max_rf,e_mag,dist_e,e_f]]
                pred=ld_model.predict_proba(data)
                prob_1=(pred[:, 1]*100)[0]
                anti_prob_1=100-prob_1
                st.metric(label="Prediction", value=f"{prob_1:.2f}% ")
                fig=go.Figure(go.Pie(values=[anti_prob_1,prob_1], hole=0.7,marker_colors=["#E8EAED","#4F8EF7"], textinfo="none"))
                fig.add_annotation(text=f"{prob_1}%", font=dict(size=28, color="black"), showarrow=False)
                st.plotly_chart(fig)

                if st.button(":red[Cancel]"):
                    st.session_state.data_sub=False
                    st.session_state.calc=False
                    st.rerun()

    else :
        tot_accr = st.number_input("Enter Total Accumulated Rainfall (in mm for 30 Days): ")
        mean_rf = tot_accr/30
        max_rf = st.number_input("Enter Maximum Rainfall in a day (in mm out of 30 Days): ")
        e_mag = st.number_input("Enter Earthquake Magnitude (MW):")
        dist_e = st.number_input("Enter Distance from epicenter (in km) :")
        e_f = e_mag/(dist_e+1)
        col1,col2=st.columns(2)            

        if st.button(":blue[Calculate]"):
            with st.spinner('Calculating Probability'):
                data = [[val_1,val_2,val_3,val_4,val_5,val_6,tot_accr,mean_rf,max_rf,e_mag,dist_e,e_f]]
                pred=ld_model.predict_proba(data)
                prob_1=(pred[:, 1]*100)[0]
                anti_prob_1=100-prob_1
                st.metric(label="Prediction", value=f"{prob_1:.2f}% ")
                fig=go.Figure(go.Pie(values=[anti_prob_1,prob_1], hole=0.7,marker_colors=["#E8EAED","#4F8EF7"], textinfo="none"))
                fig.add_annotation(text=f"{prob_1}%", font=dict(size=28, color="black"), showarrow=False)
                st.plotly_chart(fig)
                if st.button(":red[Cancel]"):
                    st.session_state.data_sub=False
                    st.session_state.calc=False
                    st.rerun()
    

    
