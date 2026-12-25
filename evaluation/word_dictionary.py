from wordfreq import top_n_list
import re

# ==========================================
# 1. COMMON ENGLISH WORDS (20,000)
# ==========================================

COMMON_WORDS = set(top_n_list("en", 20000))


# ==========================================
# 2. COMMON GRAMMAR WORDS
# ==========================================

GRAMMAR_WORDS = set("""
a an the and or but if because although while
is am are was were be been being
have has had having do does did done
can could shall should will would may might must
this that these those it its they them their
he she his her we us our you your I me my
in on at by for from with without about
above below under over between among through
during before after until since into onto
to of off up down out as than then
who whom whose which what where when why how
not no yes all any some many much more most
less few every each either neither both other
another such same different own very too also
just only even still already again always never
sometimes often usually generally perhaps maybe
here there now then today tomorrow yesterday
""".split())


# ==========================================
# 3. GENERAL TECHNICAL WORDS
# ==========================================

GENERAL_TECHNICAL_WORDS = set("""
system process method function data information structure
design analysis implementation development management
operation application performance result output input
advantages disadvantages features benefits limitations
technology technique procedure approach solution problem
purpose objective goal requirement specification standard
component module interface platform framework architecture
model concept principle theory practice strategy
planning execution control monitoring assessment evaluation
measurement calculation observation experiment research
investigation comparison classification identification
organization communication interaction integration
automation optimization transformation representation
storage retrieval processing transmission conversion
creation modification configuration installation
maintenance support security reliability availability
efficiency effectiveness flexibility scalability portability
compatibility usability accessibility accuracy precision
consistency quality productivity innovation
""".split())


# ==========================================
# 4. SOFTWARE ENGINEERING WORDS
# ==========================================

SOFTWARE_ENGINEERING_WORDS = set("""
software engineering software_development software_lifecycle
requirement requirements functional nonfunctional
verification validation testing debugging maintenance
documentation deployment implementation coding programming
design architecture analysis specification feasibility
elicitation stakeholder user customer developer engineer
project management project_planning estimation scheduling
risk assessment risk_analysis quality assurance
quality_control software_process software_product
waterfall agile scrum sprint backlog kanban
prototype prototyping incremental iterative
spiral model vmodel usecase testcase
unit_testing integration_testing system_testing
acceptance_testing regression_testing performance_testing
blackbox whitebox testing automation
modularity reusability abstraction encapsulation
inheritance polymorphism cohesion coupling
database management system frontend backend
client server web application mobile application
version_control repository git github
continuous_integration continuous_delivery
""".split())


# ==========================================
# 5. AI AND MACHINE LEARNING WORDS
# ==========================================

AI_ML_WORDS = set("""
artificial intelligence machine learning deep learning
neural network neuron perceptron dataset data_set
training testing validation prediction classification
regression clustering algorithm model parameter
hyperparameter feature label target variable
supervised unsupervised reinforcement learning
natural language processing language model
computer vision image recognition speech recognition
pattern recognition object detection
tokenization stemming lemmatization preprocessing
postprocessing text extraction text analysis
semantic similarity cosine similarity
embedding vector representation
probability confidence accuracy precision recall
f1 score confusion matrix
decision tree random forest support vector machine
linear regression logistic regression
gradient descent optimization loss function
overfitting underfitting generalization
transformer attention mechanism
large language model inference
""".split())


# ==========================================
# 6. DATABASE WORDS
# ==========================================

DATABASE_WORDS = set("""
database table row column record field
primary_key foreign_key candidate_key
relational database schema query
sql mysql sqlite postgresql oracle
insert update delete select
create alter drop truncate
join inner_join outer_join left_join right_join
index constraint trigger view
normalization denormalization
transaction commit rollback
atomicity consistency isolation durability
entity relationship entity_relationship
data_integrity data_security
backup restore recovery
""".split())


# ==========================================
# 7. WEB DEVELOPMENT WORDS
# ==========================================

WEB_WORDS = set("""
html css javascript python java flask django
php react angular nodejs
frontend backend server browser website webpage
hypertext markup stylesheet script
element attribute tag selector
form button textbox dropdown
navigation hyperlink link
request response http https
api endpoint route routing
session cookie authentication authorization
login logout registration dashboard
template static dynamic
json xml ajax
""".split())


# ==========================================
# 8. ANSWER VERIFICATION WORDS
# ==========================================

ANSWER_VERIFICATION_WORDS = set("""
answer answers question questions
answer_key model_answer student_answer
answer_sheet question_paper
descriptive objective subjective
handwritten handwriting scanned scan
optical character recognition
ocr extraction recognition
teacher student examiner evaluator
marks score grading assessment
evaluation revaluation reassessment
comparison matching keyword keywords
word_match word_matching
semantic semantic_similarity
threshold recommendation
suggested_marks awarded_marks
teacher_marks difference
confidence percentage probability
correct incorrect relevant irrelevant
similar equivalent meaning context
sentence paragraph explanation definition
example illustration conclusion
introduction summary description
""".split())


# ==========================================
# 9. ACADEMIC WORDS
# ==========================================

ACADEMIC_WORDS = set("""
define explain describe discuss illustrate
compare differentiate distinguish identify
list mention state elaborate justify
evaluate analyse analyze examine
demonstrate derive prove construct
advantages disadvantages applications
characteristics properties types categories
importance significance objectives
causes effects factors reasons
methods techniques steps stages
advantages limitations similarities differences
examples diagrams representations
conclusion summary introduction
""".split())


# ==========================================
# 10. COMBINE ALL WORDS
# ==========================================

WORD_DICTIONARY = (
    COMMON_WORDS
    | GRAMMAR_WORDS
    | GENERAL_TECHNICAL_WORDS
    | SOFTWARE_ENGINEERING_WORDS
    | AI_ML_WORDS
    | DATABASE_WORDS
    | WEB_WORDS
    | ANSWER_VERIFICATION_WORDS
    | ACADEMIC_WORDS
)

# Clean and normalize vocabulary
WORD_DICTIONARY = {
    word.lower().strip()
    for word in WORD_DICTIONARY
    if word.strip()
}

# Keep single words separately for word-level matching
SINGLE_WORDS = {
    word for word in WORD_DICTIONARY
    if re.fullmatch(r"[a-z]+", word)
}

# Save dictionary into a text file
with open("word_dictionary.txt", "w", encoding="utf-8") as file:
    for word in sorted(WORD_DICTIONARY):
        file.write(word + "\n")

print("Vocabulary dictionary created successfully!")
print("Total vocabulary entries:", len(WORD_DICTIONARY))
print("Single-word entries:", len(SINGLE_WORDS))
print("Saved as word_dictionary.txt")