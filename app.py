import streamlit as st
import numpy as np
import pickle
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow 
from tensorflow.keras.models import Model
from tensorflow.keras.applications.vgg16 import VGG16 , preprocess_input
from tensorflow.keras.preprocessing.image import load_img , img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from gtts import gTTS


vgg_model = VGG16()
vgg_model = Model(inputs = vgg_model.inputs , outputs = vgg_model.layers[-2].output)

model = load_model('model.keras',compile = False)

with open('tokenizer.pkl','rb') as f:
    tokenizer = pickle.load(f)

st.set_page_config(page_title = 'Image captioning LSTM')

#Streamlit APP

st.title('Image Caption Generator LSTM')
st.markdown("Upload an image this app will generate caption")

#Upload Image

upload_image = st.file_uploader('Choose an image',type=['jpg','jpeg','png'])

#Process the uploaded image

if upload_image is not None:
    #Diaplay loading spinner while processing

    with st.spinner('Generating caption ...'):
        #load image
        image = load_img(upload_image,target_size = (224,224))
        image = img_to_array(image)
        image = image.reshape((1,image.shape[0],image.shape[1],image.shape[2]))
        image = preprocess_input(image)

        #Extract features usind VD\GG16

        image_features = vgg_model.predict(image,verbose=0)

        #Max caption
        max_caption_length = 35

        #Define function to get word for index

        def get_word_from_index(index,tokenizer):
            return next(
                (word for word,idx in tokenizer.word_index.items() if idx==index),None
            )
        
        #Generate caption using model

        def predict_caption(model,image_features,tokenizer,max_caption_length):
            caption = 'startseq'
            for _ in range(max_caption_length):
                sequence  = tokenizer.texts_to_sequences([caption])[0]
                sequence = pad_sequences([sequence],maxlen= max_caption_length)
                yhat  = model.predict([image_features,sequence],verbose = 0)
                predicted_index = np.argmax(yhat)
                predicted_word = get_word_from_index(predicted_index,tokenizer)
                caption += ' '+predicted_word
                if predicted_word is None or predicted_word == 'endseq':
                    break
            return caption
        
        generated_caption = predict_caption(model,image_features,tokenizer,max_caption_length)
        st.subheader(generated_caption)

        #step1 Generate the audio from caption using gTTS

        tts = gTTS(generated_caption, lang='en')
        audio_path = 'predicted_caption.mp3'
        tts.save(audio_path)

        #step2: Display the audio player before the image
        st.audio(audio_path,format='audio/mp3')
        st.markdown('Genrated Caption')
        st.subheader('Uploaded Image')
        st.image(upload_image,use_container_width = True)

