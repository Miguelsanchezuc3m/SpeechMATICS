- finetune-text: Finetuning of text models for Task 1 and Task 2  
- finetune-audio: Finetuning of audio models for Task 2  
- svm.py: Creates a SVM using the text model's logits and the audio model's embeddings as inputs for Task 2  
- mlp.py: Creates a MLP using both model's embeddings as inputs for Task 2  
- infer-ensemble.py, infer-svm.py, infer-mlp.py: Respective code to generate results .csv with each of the approaches 

The necessary files can be obtained from www.codabench.org/competitions/13700/  

Pipeline: finetune-text --> finetune-audio --> svm / mlp --> infer-ensemble / infer-svm / infer-mlp  

BETO was the best performing text model after evaluation, and is thus used for both tasks.
