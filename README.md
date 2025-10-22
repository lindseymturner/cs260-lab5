[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/KbQ2_oIh)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=21162760&assignment_repo_type=AssignmentRepo)
## CS260 Lab 5: Naive Bayes

Name 1: Lindsey Turner

Name 2 (optional):

Number of Late Days Using for this lab: 0 

---

### Analysis

#### Part 2

1. In this lab we will be considering sex as a protected attribute, and seeing if we can predict sex from the remaining attributes. First, compute the fractions of males and females in the *training* data.
--- Training set composition ---
Males:   19633 (0.677)
Females: 9365 (0.323)

2. Given these ratios, if an algorithm to predict sex randomly flipped a coin for every *test* example, what confusion matrix would result? What overall classification accuracy would result?
num test examples = 7419

Test set composition:
Males:   4893
Females: 2526
Total:   7419

           predicted
           Male   Female
Actual M   2446.5     2446.5
Actual F   1263     1263

Expected overall accuracy: 0.500 (50%).

I am kind of confused about the wording on this question. I am not sure if we are supposed to use the actual test data counts or the estimates counts based on the probabilties in the training data. 

Here is the other interpretation: 
Estimated # males in test ≈ 0.677 × 7,419 ≈ 5,022.663
Estimated # females in test ≈ 0.323 × 7,419 ≈ 2,396.337

For males: 0.677 × 0.5 are correctly predicted as male, and 0.677 × 0.5 are predicted as female. 
For females: 0.323 × 0.5 are correctly predicted as female, and 0.323 × 0.5 are predicted as male.

Actual Male row: half correct, half wrong → [0.5×5022.663, 0.5×5022.663] = [2511.33, 2511.33]

Actual Female row: half correct, half wrong → [0.5×2396.337, 0.5×2396.337] = [1198.17, 1198.17]

           predicted
           Male   Female
Actual M   2511     2511
Actual F   1198     1198

Expected overall accuracy: 0.500 (50%).

This accuracy is always ~0.5 for a fair coin, regardless of class imbalance.



3. What if an algorithm always predicted the majority class? What would the confusion matrix look like in this scenario? What overall classification accuracy would result?

The training data’s majority class is Male (67.7%), so this baseline predicts “Male” for every test example.

           predicted
           Male   Female
Actual M   4,893     0
Actual F   2,526     0

Accuracy = 4,893 / 7419 = 0.6595 (65.95%)




#### Part 4

1. Just temporarily, remove the LaPlace counts from your code and run your method again. What error do you obtain? What does this error actually mean about the data?

ValueError: math domain error
Without Laplace smoothing, some feature–class combinations have zero counts, which causes log(0) underflow errors and makes the model fail to classify new examples. Applying Laplace smoothing prevents this by assigning a small nonzero probability to every possible value.

2. When trying to predict sex from the other attributes, what accuracy do you obtain? Is this higher or lower than you would expect with one of the naive strategies from Part 2?

When predicting sex from the other attributes using the uncorrected census dataset, the Naive Bayes classifier achieved an accuracy of 81.8% (6075 out of 7419 correct). This is significantly higher than either of the naive baselines from Part 2: a random guesser would achieve roughly 50% accuracy, and always predicting the majority class (male) would achieve about 66% accuracy. This indicates that many other features in the dataset — such as occupation, relationship status, or hours worked per week — strongly correlate with sex. In other words, even if we remove the “sex” column as a feature, the model can still infer it fairly accurately because the protected attribute is redundantly encoded in the data.

3. Re-run your method with the `corrected` train/test data. What accuracy do you obtain now? Explain the difference between the two datasets and why this accuracy change makes sense.

When I re-ran the Naive Bayes classifier on the corrected census dataset, the model achieved an accuracy of 77.7% (5765 out of 7419 correct). This is lower than the 81.8% accuracy obtained on the uncorrected dataset. The accuracy drops because the corrected dataset removes or adjusts features that redundantly encode information about sex such as relationships, occupations, and work patterns that were strong indirect indicators of gender in the original data. After these correlations are reduced, the model has less proxy information to rely on, so it becomes harder to infer sex from the remaining attributes. This decrease in accuracy is actually a good sign, since it means the data has been debiased to limit the ability of the model to reconstruct a protected attribute.

4. Compute the balanced error rate (BER) for your method on the corrected census data. What does this value imply?

The balanced error rate (BER) for the corrected census dataset was 0.2165. This means that, on average, the model misclassifies about 21.7% of the examples in each class. A lower BER indicates that the model performs fairly evenly across both males and females, rather than being heavily biased toward the majority class. Since the corrected dataset was designed to reduce gender-related correlations, the slightly higher BER compared to the uncorrected dataset reflects that the model now has a harder time inferring sex — which is desirable from a fairness standpoint, because it means less gender information being implied through other features.

5. What (if anything) is concerning about being able to predict such a protected attribute
from the other attributes (especially using an algorithm like Naive Bayes that does not explicitly account for feature interactions)?  If the actual "label" were "hired" or "not hired" for a job, and you
were responsible for making this decision, how would you deal with data where features were
redundantly encoded?

It is concerning that a model like Naive Bayes can predict a protected attribute such as sex with fairly high accuracy even after removing the explicit “sex” column. This shows that many other features in the dataset (for example, occupation, relationship status, or hours worked per week) are redundantly encoding gender information. In real-world settings like hiring or lending, this means a supposedly “fair” model could still discriminate indirectly against protected groups, even if the sensitive attribute isn’t included.

If I were responsible for making hiring decisions, I would check for disparate impact using the Balanced Error Rate. If the BER were low, that could imply disparate impact, so I would repair the data by adjusting or transforming features to reduce their correlation with protected attributes. 

---

### Lab Questionnaire

(None of your answers below will affect your grade; this is to help refine lab
assignments in the future)

1. Approximately, how many hours did you take to complete this lab? (provide
  your answer as a single integer on the line below)
7
2. How difficult did you find this lab? (1-5, with 5 being very difficult and 1
  being very easy)
4
3. Describe the biggest challenge you faced on this lab:
Reading in the data