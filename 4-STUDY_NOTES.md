# Study notes - questions you should be able to answer about this repo

Say the answers out loud. If one feels shaky, open `fusion.py` and find the line that answers it.

1. **What is the difference between early and late fusion?**
   Early fusion combines the features before training - one model sees the concatenated vector. Late fusion trains a model per view and combines their outputs, here by averaging predicted probabilities.

2. **Why do we scale each feature view separately before early fusion?**
   Raw pixels and statistics live on different scales. Concatenated unscaled, the larger-magnitude view dominates the SVM's distance calculations and the smaller view is ignored.

3. **When does fusion help most?**
   When the views carry complementary information and each alone is limited. Our numbers show it: with 10% training data, late fusion gains ~3 points over the best single model; with full data, only ~0.2. If one view is already near-perfect, fusion has nothing to add.

4. **Why did late fusion beat early fusion with scarce data?**
   Early fusion on 102 features with 179 training examples overfits - too many dimensions per example. Late fusion trains each model on its own smaller feature set and only merges two 10-class probability vectors, which is a much smaller estimation problem.

5. **What does late fusion need from the models?**
   Probabilities, not just labels - that is why the SVM uses `probability=True`. And a caveat: an SVM's Platt-scaled probabilities and a forest's vote fractions are not perfectly calibrated, so a careful system calibrates before averaging.

6. **How would you improve on simple averaging?**
   Weight the views by their validation performance, or learn the combination - stack a small logistic regression on the two models' outputs (stacking). Decision-level voting (majority vote on labels) is the cruder option.

7. **What limits how much late fusion can gain?**
   Error correlation. If both models misclassify the same examples, averaging changes nothing. Gains come from diversity - different feature views, different model families.

8. **What is the curse of dimensionality risk in early fusion?**
   Concatenating views inflates the feature count. With few samples the model overfits the noise. Mitigations: feature selection, PCA per view before concatenating, or more data.

9. **Map this to a real system: gender classification from signature + face.**
   Each modality gets its own handcrafted features (statistical, shape, HOG, LBP). Single-modality results were good but plateaued; fusing the feature sets boosted accuracy. That is exactly approaches C/D here: complementary views, fused.

10. **How do you evaluate a fusion claim honestly?**
    Same stratified split for every variant, report the single-view baselines next to the fused numbers, and ideally multiple seeds so a lucky split does not look like a gain.
