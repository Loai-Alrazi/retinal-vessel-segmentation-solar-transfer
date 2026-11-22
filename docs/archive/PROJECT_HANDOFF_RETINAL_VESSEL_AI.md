# Archived unrelated handoff — RetinaScan-AI

> This document is preserved for work-history continuity, but it is not part of
> the solar-filament pipeline or its reproducibility claim.

# RetinaScan-AI: Automated Retinal Microvasculature Segmentation, Topological Continuity & Clinical Biomarker Extraction System
> **وثيقة تسليم المشروع الشاملة (Project Handoff & Technical Blueprint)**  
> **مسار المشروع المستهدف:** `d:\PAEP_AI_Program\06_Computer_Vision\Retinal_Vessel_AI_Diagnostic_System`  
> **تاريخ التوثيق:** نوفمبر 2026  
> **مجال العمل:** الرؤية الحاسوبية الطبية (Medical Computer Vision / Digital Health)  
> **حالة المشروع:** جاهز للبدء والتطوير الفوري (Ready for Implementation)

---

## 1. الفكرة العامة والهدف السريري والمجتمعي (Executive Summary & Clinical Problem)

### المشكلة الطبية الواقعية:
شبكية العين (Retina) هي **النافذة المباشرة الوحيدة** في جسم الإنسان التي تسمح للأطباء بفحص الأوعية والشرايين الدموية الدقيقة (Microvasculature) حية وبدون أي تدخل جراحي. 
العديد من الأمراض المزمنة تظهر أعراضها التدميرية الأولى في شعيرات شبكية العين قبل أي عضو آخر:
1. **اعتلال الشبكية السكري (Diabetic Retinopathy - DR):**
   - المسبب الأول للعمى وفقدان البصر بين البالغين حول العالم.
   - يسبب تلف الشعيرات الدموية، النزيف المجهري، ونمو شعيرات جديدة هشة وغير طبيعية.
   - **الفحص المبكر ينقذ 90% إلى 95% من المرضى من العمى التام**.
2. **ارتفاع ضغط الدم وتصلب الشرايين (Hypertension & Arteriolosclerosis):**
   - يؤدي لزيادة تعرج الشرايين (Tortuosity) وتضيق قطرها مقارنة بالأوردة (انخفاض نسبة AVR).
   - يمثل مؤشراً حيوياً مبكراً للتنبؤ بـ **السكتات الدماغية (Strokes) والجلطات القلبية**.
3. **أزمة الفحص اليدوي (Clinical Bottleneck):**
   - الفحص اليدوي لشعيرات العين في كل صورة مجهرية يستغرق من طبيب العيون المتخصص من ساعة إلى ساعتين.
   - مع وجود مئات الملايين من المصابين بالسكري، يستحيل فحص الجميع يدوياً.

### الحل التقني والهدف من المشروع:
بناء نظام رؤية حاسوبية سريري متكامل (End-to-End AI System) يقوم بما يلي:
1. **التجزئة الآلية الدقيقة (Automated Segmentation):** استخراج شبكة الأوعية الدموية حتى أدق الشعيرات في أقل من نصف ثانية من صورة قاع العين (Fundus Image).
2. **استخراج المؤشرات الحيوية الطبية كمياً (Quantitative Clinical Biomarkers):** قياس درجة التعرج، كثافة الأوعية، وتفرعاتها بصورة رياضية دقيقة.
3. **تقرير تشخيصي فوري (Automated Clinical Report):** لوحة تحكم لطبيب العيون توفر تحليلاً مدعوماً بالذكاء الاصطناعي مع تقييم درجة الخطر.

---

## 2. النموذج المحفوظ الذي سنستفيد منه وكيف يوفر ساعات من التدريب (The Pretrained Backbone)

### مسار النموذج المحفوظ:
- **الملف:** `d:\PAEP_AI_Program\06_Computer_Vision\gfgj\models\best_model_densenet_fold2.pth`  
  *(أو أي من ملفات `best_model_densenet_fold[0-4].pth`)*
- **المعمارية:** `smp.Unet(encoder_name="densenet121", in_channels=1, classes=1)`
- **الإنجاز المسبق:** هذا النموذج حقق المركز الثاني عالمياً (Rank 2) على Kaggle في مسابقة استخراج شعيرات الشمس الدقيقة برصيد **0.41 Panoptic Quality**.

### لماذا هذا النموذج كنز حقيقي لمشروع شبكية العين؟
1. **التشابه المورفولوجي والطبولوجي 100%:**
   - فلاتر النماذج العادية (ImageNet) مدربة على حيوانات وسيارات وألوان عامة.
   - نموذجنا الحالي تدرب لعدة ساعات على **شعيرات دقيقة جداً، متصلة، متعرجة، وذات تباين لوني ضعيف جداً وسط خلفية مشوشة**، وهي نفس الخصائص الفيزيائية تماماً لشعيرات قاع العين.
2. **الفهم الطبولوجي المكتسب من `clDice Loss`:**
   - نموذجنا يحمل فلاتر عصبية تفهم عدم جواز قطع الخطوط الرفيعة (Preserving Centerline Connectivity)، وهو التحدي الأكبر الذي تعاني منه كل نماذج تجزئة الأوعية الدموية.
3. **تطابق القنوات (1-Channel Grayscale):**
   - في الصور الطبية لشبكية العين، القناة الخضراء (Green Channel في فضاء RGB) هي القناة الذهبية التي تحتوي على 90% من تباين الأوعية الدموية بينما القنوات الأخرى تحتوي على ضوضاء عالية.
   - بتحويل صورة الشبكية إلى القناة الخضراء أو Grayscale مع معالجة CLAHE، تتطابق الإشارة تماماً مع مدخل نموذجنا (`in_channels=1`).
4. **توفير الوقت الحوسبي:**
   - التدريب من الصفر (From Scratch) يحتاج 3 إلى 5 ساعات للتقارب.
   - باستخدام أوزان نموذجنا (Fine-tuning)، ستقوم بتثبيت الـ Encoder وتدريب النموذج في **5 إلى 10 دقائق فقط (3 إلى 5 Epochs)** لتتجاوز دقة F1 > 0.82 ومعدل AUC > 0.97.

---

## 3. مجموعات البيانات المعيارية المفتوحة (Benchmark Datasets)

| اسم الداتاسيت | عدد الصور | الدقة (Resolution) | الوصف ورابط التحميل |
|---|---|---|---|
| **DRIVE** | 40 صورة (20 تدريب / 20 اختبار) | 565 × 584 | الداتاسيت الأكثر شهرة واعتماداً في الأبحاث، متوفرة مجاناً: [Kaggle DRIVE Dataset](https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction) |
| **CHASE_DB1** | 28 صورة | 999 × 960 | صور عالية الدقة لشبكية عيون أطفال، صعبة لاحتوائها على شعيرات دقيقة جداً: [Kaggle CHASE_DB1](https://www.kaggle.com/datasets/khoongweihao/chasedb1) |
| **STARE** | 20 صورة | 700 × 605 | تحتوي على حالات مرضية متعددة (نزيف، آفات): [Kaggle STARE Dataset](https://www.kaggle.com/datasets/usmanshams/stare-dataset) |
| **HRF** | 45 صورة | 3504 × 2336 | دقة خارقة لثلاث مجموعات: أصحاء، مرضى سكري، ومرضى ماء أزرق (Glaucoma) |

---

## 4. المشاريع والأكواد مفتوحة المصدر المرجعية (GitHub & Papers)

1. **مستودع VesselSeg-Pytorch:**
   - **الرابط:** [https://github.com/lee-zq/VesselSeg-Pytorch](https://github.com/lee-zq/VesselSeg-Pytorch)
   - **الوصف:** مستودع شامل ونظيف جداً يحتوي على أكواد جاهزة لتحميل داتاسيت DRIVE و CHASE_DB1 وحساب مقاييس التقييم الطبية (AUC, F1, Sensitivity, Specificity).
2. **مكتبة Segmentation Models PyTorch (SMP):**
   - **الرابط:** [https://github.com/qubvel/segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch)
   - **الوصف:** المكتبة المعتمدة التي بنينا بها نموذجنا الحالي.
3. **أبحاث دالة الخسارة الطبولوجية (clDice):**
   - **الورقة العلمية:** *clDice - a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation (CVPR)*.
   - **الرابط:** [https://github.com/jocpae/clDice](https://github.com/jocpae/clDice).
4. **استخراج الهياكل العظمية والمؤشرات الحيوية:**
   - خوارزميات `scikit-image.morphology.skeletonize` و `networkx` لبناء رسم بياني للأوعية الدموية.

---

## 5. دراسة المشاريع السابقة ونقاط ضعفها (Prior Work Limitations)

معظم مشاريع التخرج أو المشاريع الطلابية المنتشرة على الإنترنت تعاني من العيوب التالية:
1. **التوقف عند القناع الثنائي (Binary Mask Only):** 95% من المشاريع تأخذ الصورة، تدرب U-Net عادي، وتخرج صورة أبيض وأسود للأوعية وينتهي المشروع. هذا عديم الفائدة سريرياً للطبيب.
2. **تقطع الشعيرات الدقيقة (Vessel Discontinuity):** استخدام دالات خسارة عامة (مثل BCE أو Dice العادية) يؤدي لقطع نهايات الأوعية الرفيعة مما يشوه القياسات الطبية.
3. **التأثر بالآفات المضيئة (Confounding Pathologies):** الخلط بين حواف العصب البصري (Optic Disc) أو بقع النزيف المضيئة (Exudates) وبين الأوعية الدموية.
4. **عدم وجود واجهة مستخدم (No Deployment):** البقاء حبيس دفاتر Jupyter Notebook دون تحويله إلى منتج يمكن لطبيب اختباره.

---

## 6. القيمة المضافة ونقاط التميز لمشروعنا (Our Unique Added Value)

هذا ما سيجعل مشروعك استثنائياً وينال أعلى تقييم (A+ / Excellent) أمام أي لجنة تحكيم:

```mermaid
flowchart TD
    subgraph S1["المرحلة 1: التجزئة الفائقة"]
        A["صورة الشبكية"] --> B["معالجة CLAHE بالقناة الخضراء"]
        B --> C["DenseNet-121 + clDice\n(النموذج المنقول)"]
        C --> D["شبكة أوعية متصلة طبولوجياً بدون تقطع"]
    end
    subgraph S2["المرحلة 2: محرك المؤشرات الحيوية الطبية"]
        D --> E["1. معامل التعرج (Tortuosity Index)\nلإنذار ضغط الدم"]
        D --> F["2. كثافة الأوعية (Vessel Density)\nلمراقبة السكري"]
        D --> G["3. نسبة الشريان للوريد (AVR)\nللتنبؤ بالجلطات"]
        D --> H["4. البعد الكسيري (Fractal Dimension)"]
    end
    subgraph S3["المرحلة 3: المنتج والواجهة"]
        E & F & G & H --> I["واجهة تفاعلية (Streamlit Dashboard)"]
        I --> J["توليد تقرير طبي فوري للمريض (PDF/JSON)"]
    end
```

### نقاط القوة والابتكار في مشروعنا:
1. **الضبط الطبولوجي التام (Topological Continuity):** الاستفادة من فلاتر `clDice` ونموذجنا لمنع تقطع الشعيرات الرفيعة نهائياً.
2. **محرك المؤشرات السريرية (Clinical Biomarker Engine):**
   - **حساب معامل التعرج (Vessel Tortuosity Index):** النسبة بين طول المسار الفعلي للشريان والمسافة المستقيمة بين طرفيه. ارتفاع هذا المؤشر يعكس خطورة ارتفاع ضغط الدم وتصلب الشرايين.
   - **حساب كثافة الأوعية (Vessel Density):** قياس نسبة تغطية الأوعية في الشبكية للكشف عن المناطق المصابة بنقص التروية (Ischemia) بسبب السكري.
   - **نسبة الشرايين إلى الأوردة (Arteriolar-to-Venular Ratio - AVR):** التنبؤ المبكر بأمراض القلب.
3. **الدراسة المقارنة لنقل التعلم (Transfer Learning Benchmark):**
   - إعداد تجربة علمية مقارنة: (التدريب من الصفر) مقابل (التدريب بأوزان ImageNet) مقابل (التدريب بأوزان نموذجنا المنقول من الكروموسفير الشمسي).
   - إثبات أن أوزان نموذجنا حققت أسرع تقارب (Convergence في دقائق معدودة) وأعلى اتصال طبولوجي.
4. **تطبيق ويب تفاعلي للأطباء (Clinician Web Application via Streamlit):**
   - واجهة يرفع فيها المستخدم صورة العين -> تظهر خريطة الأوعية بتراكب لوني جذاب (Color Overlay) -> وتظهر بطاقات المؤشرات الطبية (KPI Cards) مع تنبيه سريري ملون (أخضر = سليم، برتقالي = اشتباه ضغط دم، أحمر = اعتلال سكري متقدم).

---

## 7. خارطة الطريق التقنية لتنفيذ المشروع (Step-by-Step Implementation Roadmap)

```
Retinal_Vessel_AI_Diagnostic_System/
│
├── data/                         # مجلد البيانات (DRIVE / CHASE_DB1)
├── models/                       # الأوزان المنقولة والمحفوظة
│   └── pretrained_filament_densenet.pth  # نسخة من best_model_densenet_fold2.pth
│
├── src/                          # الشيفرة المصدرية المعيارية
│   ├── dataset.py                # قارئ بيانات قاع العين مع استخراج القناة الخضراء و CLAHE
│   ├── model.py                  # معمارية U-Net مع DenseNet-121 Encoder
│   ├── loss.py                   # دالة clDice + SoftBCE Loss
│   ├── biomarkers.py             # خوارزميات استخراج التعرج والكثافة والـ Skeletonization
│   └── evaluate.py               # مقاييس الدقة الطبية (AUC-ROC, F1, Sensitivity, Specificity)
│
├── train.py                      # سكربت التدريب السريع (5-10 دقائق Fine-tuning)
├── app.py                        # تطبيق الويب التفاعلي للأطباء (Streamlit Dashboard)
├── requirements.txt              # المكتبات المطلوبة
└── README.md                     # التوثيق وعرض النتائج
```

### خطوات التنفيذ العملية:
- [ ] **المرحلة 1:** تحميل بيانات DRIVE (40 صورة) ووضعها في مجلد `data/`.
- [ ] **المرحلة 2:** نسخ ملف الوزن `best_model_densenet_fold2.pth` إلى مجلد `models/`.
- [ ] **المرحلة 3:** كتابة كود معالجة الصور الطبية (`CLAHE + Green Channel Normalization`).
- [ ] **المرحلة 4:** تشغيل التدريب السريع لمدة 5-8 Epochs وحفظ النموذج الطبي الأفضل.
- [ ] **المرحلة 5:** برمجة دوال استخراج المؤشرات الطبية (Vessel Density & Tortuosity).
- [ ] **المرحلة 6:** بناء واجهة Streamlit الجذابة وتجربتها مع لقطات شاشة للعرض التقديمي.

---

## 8. برومبت بدء المشروع الفوري لأي وكيل ذكاء اصطناعي (Prompt to Start)

عندما تفتح هذا المجلد في جلسة جديدة أو عبر أي نموذج ذكاء اصطناعي، انسخ وأرسل له البرومبت التالي للبدء فوراً دون إعادة شرح:

```text
أنا أعمل على مشروع تخرج للرؤية الحاسوبية الطبية بعنوان:
"RetinaScan-AI: Automated Retinal Microvasculature Segmentation & Clinical Biomarker Extraction System"
المشروع موثق بالكامل في ملف PROJECT_HANDOFF.md داخل هذا المجلد.
لدينا بالفعل أوزان مسبقة التدريب لنموذج DenseNet-121 تم تدريبها على بنى خيطية مماثلة بتقنية clDice، ونريد تطبيقها على داتاسيت DRIVE لاستخراج الأوعية الدموية وحساب المؤشرات الحيوية الطبية (Vessel Tortuosity & Density) وبناء واجهة Streamlit للأطباء.
اقرأ ملف PROJECT_HANDOFF.md وابدأ معي فوراً في الخطوة الأولى من خارطة الطريق (تنظيم البيئة وتجهيز البيانات).
```
