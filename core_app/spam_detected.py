
from core_app import data_spam
from sklearn.model_selection import cross_val_score,train_test_split
from sklearn.pipeline import make_pipeline,Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix

class spam_detected:

    def __init__(self):
        
        pass


    def ejecuta_detector(self):
        #print(data_spam.list_no_spam)
        spam = data_spam.list_spam
        no_spam = data_spam.list_no_spam

        X =  no_spam + spam 
       
        y = [0] * len(no_spam) + [1] * len(spam)
        print(len(y))
#
        X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,shuffle=True,stratify=y)
        modelo = make_pipeline(TfidfVectorizer(strip_accents='unicode',lowercase=True,max_df=0.8,ngram_range=(1,3),max_features=100), MultinomialNB())
        modelo.fit(X_train,y_train)
        predicciones = modelo.predict(X_test)
#
        print('Modelo y vectorizacion guardados, correctamente')
        print(f'Presición del modelo: {accuracy_score(y_test,predicciones)*100:.2f}%')
        matriz = confusion_matrix(y_test,predicciones)
        print('Matriz de confusion')
        print(matriz)
#
        frase = ['Hemos detectado un inicio de sesión inusual desde una dirección IP desconocida (Moscú, RU)']
        prediccion = modelo.predict(frase)
        if prediccion == [1]:
            print('Este es un mensaje de spam: ',frase[0])
        else:
            print('Este no es un mensaje de spam: ',frase[0])

        

    