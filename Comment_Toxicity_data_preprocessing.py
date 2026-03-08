{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "735b260b-5f07-4a6f-a733-b16310308f74",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Project Name : Comment Toxicity.\n",
    "\n",
    "# We need to create the deep learning model which detects whether the comment is an toxic message or not using NLP."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "0fde2256-2f1d-407e-a1fb-cea81f10b8e6",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Importing important libraries:\n",
    "\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "ed611ccb-e3fd-434b-a94c-8559092b035b",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Now we need to create the function which can load the dataset.\n",
    "\n",
    "# Because we're going to create the files in modular form. For each process we need to create one python file.\n",
    "\n",
    "# Like data_preprocessing.py and model_development.py. If we need to get one particular variable or function from the other python file.\n",
    "\n",
    "# We can import that as a module in another file. That's the reason we're defining a function for futuristic purpose.\n",
    "\n",
    "\n",
    "def load_data(train_data, test_data):\n",
    "\n",
    "    # Now we have to read the csv file as pandas dataframe:\n",
    "    train_df = pd.read_csv(train_data)\n",
    "    test_df = pd.read_csv(test_data)\n",
    "    return train_df, test_df"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "48c31521-9ad3-416a-929d-b169991e3f19",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "--- Training Data Header ---\n"
     ]
    },
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>id</th>\n",
       "      <th>comment_text</th>\n",
       "      <th>toxic</th>\n",
       "      <th>severe_toxic</th>\n",
       "      <th>obscene</th>\n",
       "      <th>threat</th>\n",
       "      <th>insult</th>\n",
       "      <th>identity_hate</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>0000997932d777bf</td>\n",
       "      <td>Explanation\\nWhy the edits made under my usern...</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>000103f0d9cfb60f</td>\n",
       "      <td>D'aww! He matches this background colour I'm s...</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>000113f07ec002fd</td>\n",
       "      <td>Hey man, I'm really not trying to edit war. It...</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>0001b41b1c6bb37e</td>\n",
       "      <td>\"\\nMore\\nI can't make any real suggestions on ...</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>0001d958c54c6e35</td>\n",
       "      <td>You, sir, are my hero. Any chance you remember...</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "      <td>0</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "                 id                                       comment_text  toxic  \\\n",
       "0  0000997932d777bf  Explanation\\nWhy the edits made under my usern...      0   \n",
       "1  000103f0d9cfb60f  D'aww! He matches this background colour I'm s...      0   \n",
       "2  000113f07ec002fd  Hey man, I'm really not trying to edit war. It...      0   \n",
       "3  0001b41b1c6bb37e  \"\\nMore\\nI can't make any real suggestions on ...      0   \n",
       "4  0001d958c54c6e35  You, sir, are my hero. Any chance you remember...      0   \n",
       "\n",
       "   severe_toxic  obscene  threat  insult  identity_hate  \n",
       "0             0        0       0       0              0  \n",
       "1             0        0       0       0              0  \n",
       "2             0        0       0       0              0  \n",
       "3             0        0       0       0              0  \n",
       "4             0        0       0       0              0  "
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "--- Testing Data Header ---\n"
     ]
    },
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>id</th>\n",
       "      <th>comment_text</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>00001cee341fdb12</td>\n",
       "      <td>Yo bitch Ja Rule is more succesful then you'll...</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>0000247867823ef7</td>\n",
       "      <td>== From RfC == \\n\\n The title is fine as it is...</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>2</th>\n",
       "      <td>00013b17ad220c46</td>\n",
       "      <td>\" \\n\\n == Sources == \\n\\n * Zawe Ashton on Lap...</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>3</th>\n",
       "      <td>00017563c3f7919a</td>\n",
       "      <td>:If you have a look back at the source, the in...</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>4</th>\n",
       "      <td>00017695ad8997eb</td>\n",
       "      <td>I don't anonymously edit articles at all.</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "                 id                                       comment_text\n",
       "0  00001cee341fdb12  Yo bitch Ja Rule is more succesful then you'll...\n",
       "1  0000247867823ef7  == From RfC == \\n\\n The title is fine as it is...\n",
       "2  00013b17ad220c46  \" \\n\\n == Sources == \\n\\n * Zawe Ashton on Lap...\n",
       "3  00017563c3f7919a  :If you have a look back at the source, the in...\n",
       "4  00017695ad8997eb          I don't anonymously edit articles at all."
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "---Count of Toxic Comments Per Category\n",
      "toxic            15294\n",
      "severe_toxic      1595\n",
      "obscene           8449\n",
      "threat             478\n",
      "insult            7877\n",
      "identity_hate     1405\n",
      "dtype: int64\n"
     ]
    }
   ],
   "source": [
    "# Now we're creating we need to give the csv file path and evaluate the structure and data in the dataframe.\n",
    "\n",
    "if __name__ == \"__main__\":\n",
    "    # load the data\n",
    "    train_path = \"C:/Users/gowsa/Downloads/train.csv\"\n",
    "    test_path = \"C:/Users/gowsa/Downloads/test.csv\"\n",
    "\n",
    "    train, test = load_data(train_path, test_path)\n",
    "\n",
    "    # Displaying first few data in the training data\n",
    "    print('--- Training Data Header ---')\n",
    "    display(train.head())\n",
    "\n",
    "    # Displaying first few data in the testing data\n",
    "    print('\\n--- Testing Data Header ---')\n",
    "    display(test.head())\n",
    "\n",
    "    # Listing the target columns(The things we need to predict):\n",
    "\n",
    "    target_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']\n",
    "\n",
    "    # Checking how many toxic comments based on each category:\n",
    "\n",
    "    print('\\n---Count of Toxic Comments Per Category')\n",
    "    print(train[target_columns].sum())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "8ef880ea-683d-4adf-865d-f1e065d32527",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Now we're going to clean the comments because in comments there're special characters, punctuation, IP address etc...\n",
    "\n",
    "# We can't leave the comment_text feature as it's because the model can't able to understand the meaning of the comment with that.\n",
    "\n",
    "# In NLP we need to do that before training the model. This process is known as text preprocessing or text cleaning.\n",
    "\n",
    "import re\n",
    "import string\n",
    "\n",
    "def clean_text(text):\n",
    "\n",
    "    # Convert the text to lowercase:\n",
    "    text = text.lower()\n",
    "\n",
    "    # Removing new lines in the comments:\n",
    "    text = re.sub(r'\\n', ' ', text)\n",
    "\n",
    "    # Removing IP address in the comment_text:\n",
    "    text = re.sub(r'\\d{1,3}\\.\\d{1,3}\\.\\d{1,3}\\.\\d{1,3}', '', text)\n",
    "\n",
    "    # Removing punctuation in the comment_text (eg : !,? etc....)\n",
    "\n",
    "    text = text.translate(str.maketrans('', '', string.punctuation))\n",
    "\n",
    "    # Remove extra front and back spaces.\n",
    "\n",
    "    text = text.strip()\n",
    "\n",
    "    return text"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "0aa20868-18e1-4db4-a57a-44e1cd1a2989",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "---Cleaned Train Text Sample---\n",
      "\n",
      " explanation why the edits made under my username hardcore metallica fan were reverted they werent vandalisms just closure on some gas after i voted at new york dolls fac and please dont remove the template from the talk page since im retired now\n",
      "\n",
      "---Cleaned Test Text Sample---\n",
      "\n",
      " yo bitch ja rule is more succesful then youll ever be whats up with you and hating you sad mofuckasi should bitch slap ur pethedic white faces and get you to kiss my ass you guys sicken me ja rule is about pride in da music man dont diss that shit on him and nothin is wrong bein like tupac he was a brother toofuckin white boys get things right next time\n"
     ]
    }
   ],
   "source": [
    "# In the above user defined function we have cleaned the comment_text feature.\n",
    "\n",
    "# Now we need to apply the cleaned text function into the dataset.\n",
    "\n",
    "if __name__ == '__main__':\n",
    "\n",
    "    # Applying clean text to the comment_text column in the dataset:\n",
    "\n",
    "    train['comment_text'] = train['comment_text'].apply(clean_text)\n",
    "    test['comment_text'] = test['comment_text'].apply(clean_text)\n",
    "\n",
    "    # cross validation whether the function has worked or not:\n",
    "\n",
    "    print('---Cleaned Train Text Sample---')\n",
    "    print('\\n', train['comment_text'].iloc[0])\n",
    "    print('\\n---Cleaned Test Text Sample---')\n",
    "    print('\\n', test['comment_text'].iloc[0])"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "83caa09a-5ba2-4870-af29-29ca61f34140",
   "metadata": {},
   "outputs": [],
   "source": [
    "# The above result result clearly shows that we have successfully cleaned the comment_text feature.\n",
    "\n",
    "# Next move into Stopword Removal, tokenization and vectorization.\n",
    "\n",
    "# Stopword Removal -> which means the words like (is, a, the) can't be used to check whether the sentence is toxic or not.\n",
    "#                     So, we need to remove that which helps us to save memory and boost up the processing speed of the model.\n",
    "\n",
    "# Tokenization -> which is the concept we break the whole sentence or comments into list of individual words.\n",
    "\n",
    "# Vectorization -> which is the concept we're turning the list of individual words into numbers.\n",
    "#                  Because models understand and interprets only numbers."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "9148037a-9a93-4b68-bf3c-b845059334d5",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Defaulting to user installation because normal site-packages is not writeable\n",
      "Requirement already satisfied: tensorflow in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (2.20.0)\n",
      "Requirement already satisfied: nltk in c:\\programdata\\anaconda3\\lib\\site-packages (3.9.1)\n",
      "Requirement already satisfied: absl-py>=1.0.0 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (2.4.0)\n",
      "Requirement already satisfied: astunparse>=1.6.0 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (1.6.3)\n",
      "Requirement already satisfied: flatbuffers>=24.3.25 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (25.12.19)\n",
      "Requirement already satisfied: gast!=0.5.0,!=0.5.1,!=0.5.2,>=0.2.1 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (0.7.0)\n",
      "Requirement already satisfied: google_pasta>=0.1.1 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (0.2.0)\n",
      "Requirement already satisfied: libclang>=13.0.0 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (18.1.1)\n",
      "Requirement already satisfied: opt_einsum>=2.3.2 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (3.4.0)\n",
      "Requirement already satisfied: packaging in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (24.2)\n",
      "Requirement already satisfied: protobuf>=5.28.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (5.29.3)\n",
      "Requirement already satisfied: requests<3,>=2.21.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (2.32.3)\n",
      "Requirement already satisfied: setuptools in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (72.1.0)\n",
      "Requirement already satisfied: six>=1.12.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (1.17.0)\n",
      "Requirement already satisfied: termcolor>=1.1.0 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (3.3.0)\n",
      "Requirement already satisfied: typing_extensions>=3.6.6 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (4.12.2)\n",
      "Requirement already satisfied: wrapt>=1.11.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (1.17.0)\n",
      "Requirement already satisfied: grpcio<2.0,>=1.24.3 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (1.78.0)\n",
      "Requirement already satisfied: tensorboard~=2.20.0 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (2.20.0)\n",
      "Requirement already satisfied: keras>=3.10.0 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (3.13.2)\n",
      "Requirement already satisfied: numpy>=1.26.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (2.1.3)\n",
      "Requirement already satisfied: h5py>=3.11.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorflow) (3.12.1)\n",
      "Requirement already satisfied: ml_dtypes<1.0.0,>=0.5.1 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorflow) (0.5.4)\n",
      "Requirement already satisfied: charset-normalizer<4,>=2 in c:\\programdata\\anaconda3\\lib\\site-packages (from requests<3,>=2.21.0->tensorflow) (3.3.2)\n",
      "Requirement already satisfied: idna<4,>=2.5 in c:\\programdata\\anaconda3\\lib\\site-packages (from requests<3,>=2.21.0->tensorflow) (3.7)\n",
      "Requirement already satisfied: urllib3<3,>=1.21.1 in c:\\programdata\\anaconda3\\lib\\site-packages (from requests<3,>=2.21.0->tensorflow) (2.3.0)\n",
      "Requirement already satisfied: certifi>=2017.4.17 in c:\\programdata\\anaconda3\\lib\\site-packages (from requests<3,>=2.21.0->tensorflow) (2025.4.26)\n",
      "Requirement already satisfied: markdown>=2.6.8 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorboard~=2.20.0->tensorflow) (3.8)\n",
      "Requirement already satisfied: pillow in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorboard~=2.20.0->tensorflow) (11.1.0)\n",
      "Requirement already satisfied: tensorboard-data-server<0.8.0,>=0.7.0 in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from tensorboard~=2.20.0->tensorflow) (0.7.2)\n",
      "Requirement already satisfied: werkzeug>=1.0.1 in c:\\programdata\\anaconda3\\lib\\site-packages (from tensorboard~=2.20.0->tensorflow) (3.1.3)\n",
      "Requirement already satisfied: click in c:\\programdata\\anaconda3\\lib\\site-packages (from nltk) (8.1.8)\n",
      "Requirement already satisfied: joblib in c:\\programdata\\anaconda3\\lib\\site-packages (from nltk) (1.4.2)\n",
      "Requirement already satisfied: regex>=2021.8.3 in c:\\programdata\\anaconda3\\lib\\site-packages (from nltk) (2024.11.6)\n",
      "Requirement already satisfied: tqdm in c:\\programdata\\anaconda3\\lib\\site-packages (from nltk) (4.67.1)\n",
      "Requirement already satisfied: wheel<1.0,>=0.23.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from astunparse>=1.6.0->tensorflow) (0.45.1)\n",
      "Requirement already satisfied: rich in c:\\programdata\\anaconda3\\lib\\site-packages (from keras>=3.10.0->tensorflow) (13.9.4)\n",
      "Requirement already satisfied: namex in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from keras>=3.10.0->tensorflow) (0.1.0)\n",
      "Requirement already satisfied: optree in c:\\users\\gowsa\\appdata\\roaming\\python\\python313\\site-packages (from keras>=3.10.0->tensorflow) (0.19.0)\n",
      "Requirement already satisfied: MarkupSafe>=2.1.1 in c:\\programdata\\anaconda3\\lib\\site-packages (from werkzeug>=1.0.1->tensorboard~=2.20.0->tensorflow) (3.0.2)\n",
      "Requirement already satisfied: colorama in c:\\programdata\\anaconda3\\lib\\site-packages (from click->nltk) (0.4.6)\n",
      "Requirement already satisfied: markdown-it-py>=2.2.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from rich->keras>=3.10.0->tensorflow) (2.2.0)\n",
      "Requirement already satisfied: pygments<3.0.0,>=2.13.0 in c:\\programdata\\anaconda3\\lib\\site-packages (from rich->keras>=3.10.0->tensorflow) (2.19.1)\n",
      "Requirement already satisfied: mdurl~=0.1 in c:\\programdata\\anaconda3\\lib\\site-packages (from markdown-it-py>=2.2.0->rich->keras>=3.10.0->tensorflow) (0.1.0)\n"
     ]
    }
   ],
   "source": [
    "# Installing important libraries for stopwords downloading, tokenization and vectorization.\n",
    "\n",
    "import sys\n",
    "!{sys.executable} -m pip install tensorflow nltk"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "ce1df3ae-b108-4f1b-bce4-cbb42c635c80",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Importing important libraries:\n",
    "\n",
    "import nltk\n",
    "from nltk.corpus import stopwords\n",
    "import tensorflow as tf\n",
    "from tensorflow.keras.layers import TextVectorization\n",
    "\n",
    "\n",
    "# First we need to define a function to ensure the stopwords are downloaded.\n",
    "\n",
    "def remove_stopwords(text):\n",
    "\n",
    "    try:\n",
    "        stop_words = set(stopwords.words('english'))\n",
    "    except:\n",
    "        nltk.download('stopwords')\n",
    "        stop_words = set(stopwords.words('english'))\n",
    "\n",
    "    words = text.split()\n",
    "    filtered_words = [w for w in words if w not in stop_words]\n",
    "    return \" \".join(filtered_words)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "4e6f8649-b05b-4187-b28c-2e13009f8423",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Original Words : explanation edits made username hardcore metallica\n",
      "Vectorized(first 5 numbers) : [ 531   45   48  523 4475]\n",
      "Vocabulary Size: 200000 words\n",
      "Test Set Processed: 153164 comments ready.\n"
     ]
    }
   ],
   "source": [
    "# We have successfully defined a function for removing stopwords.\n",
    "\n",
    "# Now, we have to do tokenization and vectorization using tensorflow:\n",
    "\n",
    "if __name__ == '__main__':\n",
    "\n",
    "    # removing stopwords\n",
    "\n",
    "    train['comment_text'] = train['comment_text'].apply(remove_stopwords)\n",
    "    test['comment_text'] = test['comment_text'].apply(remove_stopwords)\n",
    "\n",
    "    # Vectorization:\n",
    "\n",
    "    max_features = 200000\n",
    "\n",
    "    vectorizer = TextVectorization(max_tokens = max_features, output_sequence_length = 1800, output_mode = 'int')\n",
    "\n",
    "    # Now we need to make the model to learn the words and make the id's for it.\n",
    "\n",
    "    # for that we need to use adapt function. It learns the words memorize the id's but doesn't give it as output.\n",
    "    \n",
    "    vectorizer.adapt(train['comment_text'].values)\n",
    "\n",
    "    # The learning part has been done using the adapt methods.\n",
    "\n",
    "    # Now we need to do vectorization which is making the single words as numbers. So that the model can learn easily.\n",
    "\n",
    "    vectorized_train = vectorizer(train['comment_text'].values)\n",
    "    vectorized_test = vectorizer(test['comment_text'].values)\n",
    "\n",
    "    # Now verification print:\n",
    "    # Printing first 50 characters from the original text.\n",
    "    print(f\"Original Words : {train['comment_text'].iloc[0][:50]}\")\n",
    "\n",
    "    # we need to check how the words are converted into numericals\n",
    "    print(f\"Vectorized(first 5 numbers) : {vectorized_train[0][:5].numpy()}\")\n",
    "\n",
    "    # Now we need to check how many unique words are in our dictionary.\n",
    "\n",
    "    print(f\"Vocabulary Size: {len(vectorizer.get_vocabulary())} words\")\n",
    "\n",
    "    # cross validating the test dataset shape:\n",
    "    \n",
    "    print(f\"Test Set Processed: {vectorized_test.shape[0]} comments ready.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "76400218-f883-4c11-ac91-3acf45703445",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Based on the above we have successfully cleaned the comment_text feature and removed stopwords.\n",
    "\n",
    "# And also did tokenization and vectorization in the comment_text feature.\n",
    "\n",
    "# Based on this we need to build the model.\n",
    "\n",
    "# The data preprocessing has been done successfully."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a6ab182d-5a5c-44c5-9a4c-bc6531a90831",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "eaabd61c-5fc7-4727-9140-0f839e2eb518",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "427f2342-d8b2-4bdc-a3ee-28489fa3527c",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "ec2e965b-b565-48fd-ae9a-4ba1b8e158df",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "6a5ffd32-8eac-4f1f-a53b-4a0338558f05",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "81c90799-d508-4413-a9dd-ff8254c525b4",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "cd8bfe2a-1019-41ad-bab9-82b8223d56ea",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "da814606-a5f4-4e84-acff-b94ab2a2bb31",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "dd248c4f-0e96-4159-a930-75246184b5e8",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "59735199-280f-4313-9694-29995575b213",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f0520c8c-b88f-4890-ba26-e098d76eadf3",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c76a2085-0768-4da6-beab-e6c794543a7d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "4fd38dd4-1ca4-41a3-a48f-bcfacffc8aa6",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "02fbbba8-88b6-499d-9daa-2d58729c0b3d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "edb0af1b-3bf4-40aa-aea8-1d371fd8a54f",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "30235920-1ce2-4661-9ba9-49dd2ce00084",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "23563725-621e-46b0-acc6-03420689972d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c3dc8fe6-ea73-46bb-a980-14f8919ae1ef",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "381ef242-81e2-4fae-9928-74c12765a049",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "08938f3c-988a-4e3f-aec1-b7dcb5f45e41",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "e6500b0b-d1af-44e1-9224-751a964bf865",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "040836de-d6aa-46c1-adeb-527b5b57b19d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "840d335b-9f76-41a5-80bf-79b6da0ab8ff",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "1ffa35da-3231-40cb-9cc6-e8e8df1da8a7",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c71a8e47-2f12-419b-b347-52758c07ec8a",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "bb415109-2b82-41e9-b083-56eebe4629c4",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "093f8a75-1da4-422f-b75e-1662c5b2af29",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "529ff502-f9c9-4d86-956e-c3f5aa7cb7e2",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "7b0189a2-1c95-40c1-873b-eafba76cdf7d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f4126289-27cb-458b-8101-9f758d8b6b4a",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f9882dc0-560f-46e2-bf98-9ec34f910a64",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c796c132-4af5-41a6-a382-c639f8356342",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9dee776e-877e-41cf-b100-45c36816a05d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "7918fbfe-3ba0-45f1-877b-57c8f473d365",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "8805608d-9c51-4349-a8b7-36d55b18d746",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c0b264f4-ee88-49e8-9de9-e654994fc272",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a6201a41-7abe-4f3b-94d6-59251be1e891",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "b0fe6235-d438-4be2-99c8-a81f4a39829f",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "34732cc9-2c1b-4b76-ba86-1ce4c10902b3",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "cd585874-ca0d-453f-ac78-f9db75bea1cb",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9e74a251-5a98-467b-8206-6695e511fc67",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "768bcb00-4e68-4eb8-9602-17efe47e605d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "ddbf5110-0909-4f0f-a450-0d4858e4e8df",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "3e51ffa3-4bea-45ec-aeca-a908cc399e46",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "60df1030-6dd4-4531-aada-2630ffecabdb",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "32c11218-8c44-4619-9ac8-5938c4c5ffca",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "fbca4ca3-f8be-4739-8394-4e797bc237e2",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "fe45dee8-87d0-45dd-9715-b2f6cebfc481",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "7529267a-60e7-4510-8383-e3756e5f5b37",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "e00a982d-e051-430c-8d21-91d8e8c01507",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "b745dc09-9e2d-4094-886b-4c25236cd339",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "ae3b6e15-07f6-4fcd-be6b-8f53abc86eec",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "fd61e936-0111-4ace-be1a-d3075e5751c7",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "8218714a-dd81-4826-bf98-59c507e0dd7a",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5f0be5a3-0d61-4c0b-bad8-415daa8753df",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "d2fcf5da-5c4c-44be-b336-f68d17aae045",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "4b8cae6e-3a8d-41d8-8ca0-431a2c0bc65d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "cf3eb79a-4814-4a28-8e76-411394c73304",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5b345d15-5398-4986-8cfc-d4d7d20e1bb5",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5bcbbda0-538b-4d23-bc55-2e7963a6cf34",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "383f63a0-5e67-443b-88cb-452d5e92324a",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "976f636b-9209-4c96-9500-7d38867fbc33",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "818ce031-49db-4a5c-a6f1-80f130909248",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f3dbe4db-a3bd-4a00-b622-e32497a49e2c",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9ae4b610-09a0-4e12-b304-fb16df1fe8b4",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "b0b16561-f112-4a14-9746-6074c3d237ed",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9a20dbfc-07fd-4cd3-8fb5-28474032d876",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "de38da0a-0fd7-45a6-8abc-5e6028f7272a",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "add64297-7d6c-45da-8f39-9ddaee09c269",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "fbc90c78-2b04-40fc-b466-859166c2f936",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "d0226d62-c174-4381-981e-96b8cbafd81e",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "02355f6b-b678-4316-a4dd-44599d4240a0",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "0780607a-bce8-43f7-ad1a-510cccc7bed8",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "0757ddeb-c20b-4199-a4b1-fdeed8fb2e59",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "dda1be27-a6e8-4b40-91af-66c2366fdd46",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "0be282c2-ec8e-43a8-ac5f-23c7e4fdc597",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "ae6008f5-72e2-4ea4-a10c-50e13014e48b",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "14cd0bfb-03d9-4b09-9fe7-805ace1d6dec",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "3f137ac5-b65c-4a9c-b2f0-9752d4103a23",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "37c45160-e44c-467c-b540-bbf6083e136c",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "1b420124-88b2-4ce5-ad67-22d34220797f",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c3136823-a3a6-4bc8-b7aa-b539b99a175f",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a1dfc2c7-26d2-4594-b874-bf388e53205e",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5356e397-18c5-455e-be00-28e8a5ed58b9",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a2d08f92-7f8d-4888-8a73-03009fc9bf68",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "748c453c-ef63-43f8-b455-b5787bd9350d",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "338ae49e-0f8d-4d54-9c82-7f89150b493f",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "e2b7e448-003b-42b6-bbcc-c2e9d7fb594e",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
