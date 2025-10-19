[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/KbQ2_oIh)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=21162760&assignment_repo_type=AssignmentRepo)
## CS260 Lab 5: Naive Bayes

Name 1:

Name 2 (optional):

Number of Late Days Using for this lab:

---

### Analysis

#### Part 2

1. In this lab we will be considering sex as a protected attribute, and seeing if we can predict sex from the remaining attributes. First, compute the fractions of males and females in the *training* data.

2. Given these ratios, if an algorithm to predict sex randomly flipped a coin for every *test* example, what confusion matrix would result? What overall classification accuracy would result?

3. What if an algorithm always predicted the majority class? What would the confusion matrix look like in this scenario? What overall classification accuracy would result?

#### Part 4

1. Just temporarily, remove the LaPlace counts from your code and run your method again. What error do you obtain? What does this error actually mean about the data?

2. When trying to predict sex from the other attributes, what accuracy do you obtain? Is this higher or lower than you would expect with one of the naive strategies from Part 2?

3. Re-run your method with the `corrected` train/test data. What accuracy do you obtain now? Explain the difference between the two datasets and why this accuracy change makes sense.

4. Compute the balanced error rate (BER) for your method on the corrected census data. What does this value imply?

5. What (if anything) is concerning about being able to predict such a protected attribute
from the other attributes (especially using an algorithm like Naive Bayes that does not explicitly account for feature interactions)?  If the actual "label" were "hired" or "not hired" for a job, and you
were responsible for making this decision, how would you deal with data where features were
redundantly encoded?

---

### Lab Questionnaire

(None of your answers below will affect your grade; this is to help refine lab
assignments in the future)

1. Approximately, how many hours did you take to complete this lab? (provide
  your answer as a single integer on the line below)

2. How difficult did you find this lab? (1-5, with 5 being very difficult and 1
  being very easy)

3. Describe the biggest challenge you faced on this lab:
