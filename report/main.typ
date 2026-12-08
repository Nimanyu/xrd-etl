#let R = json("/results/results.json")
#let S = R.simpod.results
#let E = R.rruff.results
#let P = R.positive_control

#let f(x, d: 3) = str(calc.round(x, digits: d))
#let pct(x) = f(100 * x, d: 2) + "%"

#set document(
  title: "Space Group Classification of Powder X-Ray Diffraction Patterns",
  author: "Nimanyu Joshi",
)

#set page(margin: 2.2cm, numbering: "1")
#set text(font: "New Computer Modern", size: 11pt)
#set heading(numbering: "1.1")
#set par(justify: true)

#align(center)[
  #text(18pt, weight: "bold")[
    Space Group Classification of Powder X-Ray
    Diffraction Patterns Using Machine Learning
  ]
  #v(0.6em)
  Nimanyu Joshi

  EMA 5937 -- ML for Materials Science

  Model and Report Part II
]

= Motivation

Powder X-ray diffraction (XRD) is widely used to
identify crystalline materials. Conventional analysis
relies on peak identification, crystallographic
constraints, reference databases, and refinement.

Machine learning offers a complementary approach
in which relationships between diffraction patterns
and crystallographic labels are learned from
examples.

This project investigates classification of five
crystallographic space groups using one-dimensional
diffraction intensity patterns. The primary research
question is whether a model trained exclusively on
simulated diffraction patterns can generalize to
experimental diffraction data.

This classification task differs from the phase
fraction regression investigated in Part I.

The present work does not establish that machine
learning is superior to conventional crystallographic
analysis.

= Data

== Simulated dataset

The simulated data originate from the Simulated
Powder X-Ray Diffraction Open Database (SIMPOD)
@simpod.

The five most frequent space groups in the available
Structures_Test.csv file were selected: 14, 2, 15,
19, and 4.

A custom stratified random row split was performed
using seed 42. Approximately 70%, 15%, and 15% of
the selected patterns were assigned to training,
validation, and testing, respectively.

This is not the original SIMPOD benchmark split.

== Experimental dataset

Experimental RRUFF diffraction patterns were
obtained from the AGI-XRDs repository associated
with @agi.

Of the 908 available experimental patterns, 274
belong to the five selected space groups.

Experimental patterns were excluded from training
and model selection. They were used exclusively
to evaluate simulated-to-experimental transfer.

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    table.header(
      [*Space group*],
      [*Train*],
      [*Validation*],
      [*Sim. test*],
      [*Exp. test*],
    ),
    [14], [5847], [1253], [1254], [102],
    [2],  [4304], [922],  [923],  [91],
    [15], [1571], [336],  [338],  [71],
    [19], [998],  [213],  [215],  [6],
    [4],  [718],  [154],  [155],  [4],
    [*Total*], [*13438*], [*2878*],
    [*2885*], [*274*],
  ),
  caption: [Class distributions and data partitions.]
)

== Data storage and preprocessing

Both datasets are stored in a DuckDB database
containing four physical tables:

- datasets: source and provenance information.
- patterns: sample identifiers and partitions.
- pattern_points: diffraction angle and intensity.
- phases: crystallographic space-group labels.

Individual diffraction points are stored as scalar
values rather than arrays. The logical key for
each point is its pattern identifier and point index.

The complete database contains 19,475 patterns
and 210,160,624 diffraction points.

SIMPOD patterns contain 10,824 intensity values.
The experimental patterns contain 8,500 values.

Experimental patterns are interpolated onto the
nominal SIMPOD angular grid spanning 5 to 90
degrees. Exact SIMPOD angular calibration remains
unverified.

Average pooling reduces the simulated and
interpolated experimental patterns to 1,353
intensity values for the final CNN experiments.
Each pattern is normalized by its maximum intensity.

The original dataset partitions are preserved
during database extraction and tensor generation.


== Exploratory data analysis

PCA and UMAP were applied to a balanced subset of
2,500 SIMPOD training patterns, containing 500
samples from each space group.

Both transformations were fitted exclusively on
simulated training data. The 274 experimental
patterns were subsequently projected into the
same embedding spaces.

#figure(
  image("/results/pca.png", width: 100%),
  caption: [PCA projection colored by space group
    and dataset source.]
)

The first two principal components explain
approximately 8% of the training subset variance.
Substantial overlap is observed between all five
space groups.

#figure(
  image("/results/umap.png", width: 100%),
  caption: [UMAP projection colored by space group
    and dataset source.]
)

UMAP was performed using 15 nearest neighbors,
a minimum distance of 0.1, Euclidean distance,
and random seed 42.

The space groups exhibit substantial overlap.
Experimental patterns occupy overlapping regions
but exhibit different relative concentrations.

These observations are consistent with the
classification and transfer-learning challenges
investigated in this project. However, overlap
in two-dimensional projections does not establish
inseparability in the original feature space.

The simulated visualization subset is class-balanced,
whereas the experimental dataset is imbalanced.
Consequently, differences in embedding density
cannot be attributed exclusively to domain shift.


= Model development

== Multilayer perceptrons

Preliminary experiments investigated multilayer
perceptrons (MLPs) with varying widths, depths,
class weighting, and input resolutions.

Downsampling was investigated to reduce input
dimensionality and computational cost.

These exploratory experiments motivated the use
of convolutional architectures, which exploit
local relationships between nearby diffraction
intensity values.

The supplementary MLP experiment scripts are
retained in the repository.

== Convolutional neural networks

The original CNN contains three convolutional
blocks with kernel size 7, ReLU activation, and
max pooling.

The selected model uses 32, 64, and 128 channels
in successive convolutional layers.

The resulting feature map is flattened and passed
through a fully connected layer with 128 neurons,
followed by dropout and a five-class output layer.

Flattening preserves information about the angular
positions of diffraction features, which is important
for crystallographic classification.

A regularized CNN was investigated using batch
normalization, increased dropout, stronger weight
decay, label smoothing, and a smaller fully
connected layer containing 64 neurons.

#figure(
  table(
    columns: 3,
    table.header(
      [*Parameter*],
      [*Original CNN*],
      [*Regularized CNN*],
    ),
    [Convolution channels], [32, 64, 128],
      [32, 64, 128],
    [Dense width], [128], [64],
    [Dropout], [0.15], [0.30],
    [Weight decay], [0.0001], [0.001],
    [Label smoothing], [0], [0.05],
    [Batch normalization], [No], [Yes],
    [Learning rate], [0.001], [0.001],
    [Batch size], [128], [128],
    [Parameters],
      [#S.original_cnn.parameters],
      [#S.moderate_cnn.parameters],
  ),
  caption: [Comparison of final CNN architectures.]
)

Both models were trained using AdamW and
cross-entropy-based objectives.

The original CNN checkpoint was selected using
validation macro-F1. The regularized checkpoint
was selected using a validation-loss constraint
and macro-F1.

The selected checkpoints correspond to epochs
#S.original_cnn.epoch and #S.moderate_cnn.epoch,
respectively.

= Evaluation methodology

Accuracy measures the fraction of correctly
classified patterns.

Balanced accuracy is the mean recall across
the five classes.

Macro-F1 is the unweighted mean of the individual
class F1 scores, where

$ F_1 = (2 P R) / (P + R) $

and $P$ and $R$ are precision and recall.

Macro-F1 and balanced accuracy are particularly
important because the datasets are imbalanced.

Unweighted cross-entropy and the mean confidence
of incorrect predictions are also reported.

== Negative control

The negative control always predicts the most
frequent training class, space group 14.

For probabilistic cross-entropy evaluation,
the negative control uses class probabilities
estimated from the training distribution.

== Positive control

A separate artificial dataset was generated using
Gaussian diffraction peaks with five distinguishable
peak families.

Random variation was introduced in peak position,
height, width, background, and noise.

An MLP was trained on 2,000 artificial patterns,
validated on 500 patterns, and tested on an
independent set of 500 patterns.

This control evaluates whether the learning
implementation can recover a deliberately
distinguishable classification problem.

Unlike the oracle control in Part I, its test
predictions are produced by a trained model.

#figure(
  image("/results/positive_control/training_curve.png",
    width: 85%),
  caption: [Learning curves for the trained
    positive-control model.]
)

The positive-control test accuracy is
#pct(P.test.accuracy), with macro-F1 of
#f(P.test.macro_f1).

The corresponding dummy accuracy is
#pct(P.dummy_test.accuracy).

This demonstrates successful learning on the
artificial task, but does not establish that the
real crystallographic classification problem is
equally separable.

= Results

== Learning curves

#figure(
  image("/results/cnn_search/all_learning_curves.png",
    width: 100%),
  caption: [Training and validation behavior during
    CNN width exploration.]
)

#figure(
  image("/results/moderate_cnn/all_learning_curves.png",
    width: 90%),
  caption: [Learning curves for the regularized CNN.]
)

The original CNN exhibits a substantial training
and validation performance gap, consistent with
overfitting.

Regularization reduces model capacity and prediction
confidence, but does not necessarily improve
classification of minority space groups.

== Held-out classification

#let row(name, dataset, m) = (
  [#name],
  [#dataset],
  [#pct(m.accuracy)],
  [#pct(m.balanced_accuracy)],
  [#f(m.macro_f1)],
  [#f(m.loss)],
)

#figure(
  table(
    columns: 6,
    align: (left, left, right, right, right, right),
    table.header(
      [*Model*], [*Data*], [*Acc.*],
      [*Bal. acc.*], [*F1*], [*Loss*],
    ),
    ..row("Dummy", "Sim.", S.dummy),
    ..row("CNN", "Sim.", S.original_cnn),
    ..row("Reg. CNN", "Sim.", S.moderate_cnn),
    ..row("Dummy", "Exp.", E.dummy),
    ..row("CNN", "Exp.", E.original_cnn),
    ..row("Reg. CNN", "Exp.", E.moderate_cnn),
  ),
  caption: [Final simulated and experimental
    test results.]
)

#figure(
  image("/results/model_comparison.png",
    width: 100%),
  caption: [Comparison of classification
    performance across simulated and experimental
    test datasets.]
)

== Confusion matrices

#figure(
  image("/results/final_simpod_test/confusion_matrices.png",
    width: 100%),
  caption: [Confusion matrices for simulated
    SIMPOD test patterns.]
)

#figure(
  image("/results/final_rruff_test/confusion_matrices.png",
    width: 100%),
  caption: [Confusion matrices for experimental
    RRUFF test patterns.]
)

== Prediction confidence

#figure(
  table(
    columns: 3,
    table.header(
      [*Model*],
      [*Simulated*],
      [*Experimental*],
    ),
    [Original CNN],
    [#pct(S.original_cnn.mean_incorrect_confidence)],
    [#pct(E.original_cnn.mean_incorrect_confidence)],
    [Regularized CNN],
    [#pct(S.moderate_cnn.mean_incorrect_confidence)],
    [#pct(E.moderate_cnn.mean_incorrect_confidence)],
  ),
  caption: [Mean prediction confidence among
    incorrectly classified samples.]
)

= Discussion

The original CNN improves macro-F1 relative to
the majority-class baseline on both datasets.

However, its experimental macro-F1 decreases
from #f(S.original_cnn.macro_f1) to
#f(E.original_cnn.macro_f1).

This decrease is consistent with a generalization
challenge when transferring from simulated to
experimental diffraction data.

Possible contributing factors include peak
broadening, preferred orientation, background,
instrumental variation, and differences in material
distributions.

The regularized CNN achieves lower cross-entropy
and lower confidence on incorrect predictions
than the original CNN, but its macro-F1 is also
lower.

Consequently, regularization does not provide
an unambiguous improvement in classification
performance.

Furthermore, both CNNs have higher experimental
cross-entropy than the probabilistic dummy
baseline.

The models therefore remain insufficiently
reliable for practical crystallographic
classification.

= Limitations

- Structure identifiers were unavailable in the
  SIMPOD CSV. Independence between related
  structures across partitions cannot be guaranteed.
- The SIMPOD test partition was evaluated during
  preliminary MLP development and was therefore
  not completely untouched throughout the project.
- The experimental and simulated datasets have
  different class distributions.
- Only ten experimental patterns belong to
  space groups 19 and 4 combined.
- The precise SIMPOD angular calibration remains
  unverified.
- Several regularization parameters were changed
  simultaneously, preventing attribution of the
  observed changes to a single parameter.
- Lower confidence on incorrect predictions does
  not by itself establish improved calibration.
- The positive control tests an MLP rather than
  the final CNN architecture.
- The study is limited to five space groups and
  does not establish superiority over conventional
  crystallographic identification.

= Conclusions

This work establishes a machine-learning pipeline
for five-class space-group classification from
powder XRD patterns.

A trained artificial positive control demonstrates
successful learning on a simplified classification
problem.

Both CNNs outperform the majority-class predictor
in macro-F1 on simulated and experimental data,
but their absolute performance remains limited.

The results highlight challenges associated with
class imbalance, overfitting, and transfer from
simulated to experimental diffraction patterns.

Future work should investigate physically
motivated augmentation, structure-independent
data splitting, class balancing, and training
with experimental data.

= Reproducibility

The intended workflow is executed using `just`
and the containerized Makefile.

The pipeline downloads the pinned source datasets,
builds DuckDB, generates tensors, trains the final
models and positive control, evaluates the models,
produces figures, and compiles this report.

The prepared SIMPOD subset is distributed through
Hugging Face with SHA-256 checksums.

#link("https://huggingface.co/datasets/nimanyuj/simpod-five-class")[
  SIMPOD five-class dataset
]

The experimental dataset is retrieved from a
pinned revision of the AGI-XRDs repository.

#link("https://github.com/AGI-init/XRDs")[
  AGI-XRDs repository
]

Earlier architecture exploration scripts are
provided as supplementary experiments.

All final reported performance metrics are
read from generated JSON results rather than
hardcoded into the report.

#bibliography("refs.bib", style: "ieee")
