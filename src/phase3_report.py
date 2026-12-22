"""Generate the Persian benchmark report from the saved evaluation tables."""

import json

import pandas as pd
import yaml

from .phase2_report import fa, num, table
from .phase3 import CONFIG, OUT, ROOT


NAMES = {
    'majority': 'اکثریت',
    'metadata_logistic': 'فراداده',
    'image_logistic': 'تصویر',
    'image_knn': 'همسایهٔ تصویری',
    'fusion_logistic': 'ترکیب',
}
SPLIT_NAMES = {'train': 'آموزش', 'validation': 'اعتبارسنجی', 'test': 'آزمون'}
COHORTS = {'all': 'همه', 'true_rare': 'گونهٔ واقعی کم‌نمونه', 'predicted_rare': 'گونهٔ پیش‌بینی‌شده کم‌نمونه'}
ERROR_TYPES = {'rare_fusion_error': 'خطا روی گونهٔ کم‌نمونه',
               'fusion_corrects_image': 'اصلاح با ترکیب', 'fusion_breaks_image': 'خطا با ترکیب'}


def species_name(name):
    return rf'\species{{{name}}}'


def picture(name):
    return rf'\begin{{center}}\includegraphics[width=\textwidth]{{../figures/phase3/{name}.png}}\end{{center}}'


def main():
    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    coverage = pd.read_csv(OUT / 'split_audit.csv')
    search = pd.read_csv(OUT / 'model_selection.csv')
    selection = search.loc[search.selected].set_index('model')
    scores = pd.read_csv(OUT / 'benchmark.csv').set_index(['split', 'model'])
    test = scores.loc['test']
    intervals = pd.read_csv(OUT / 'test_bootstrap.csv').set_index('contrast')
    per_class = pd.read_csv(OUT / 'test_per_class.csv')
    class_image = per_class.loc[per_class.model.eq('image_logistic')].set_index('species_id')
    class_fusion = per_class.loc[per_class.model.eq('fusion_logistic')].set_index('species_id')
    calibration = pd.read_csv(OUT / 'test_calibration.csv').set_index(['model', 'cohort'])
    examples = pd.read_csv(OUT / 'test_error_examples.csv')
    confusion = pd.read_csv(OUT / 'test_confusion.csv')
    contrast = summary['primary_result']
    preamble = (ROOT / 'reports/phase2.tex').read_text(encoding='utf-8').split(r'\begin{document}')[0]
    preamble = preamble.replace('گزارش فاز دوم', 'گزارش فاز سوم')

    parts = [preamble, r'''\begin{document}
\begin{center}
{\LARGE\bfseries شناسایی گونه‌های پرندگان}\\[3mm]
{\Large با تصویر، مکان و فصل}\\[4mm]
{\large پروژهٔ درس تحلیل داده، مسیر «ج»}\\[2mm]
فاز سوم ـ مدل‌سازی پیش‌بینانه و طراحی آزمایش
\end{center}
\section*{۱. هدف و طرح آزمایش}
برای هر مشاهدهٔ تصویری، هدف پیش‌بینی \tech{species_id} از میان ۱۲ گونهٔ منتخب است. عکس‌ها، مکان عمومی و ماه میلادی در زمان ثبت مشاهده در دسترس‌اند. خروجی، گونهٔ پیشنهادی و احتمال هر گونه برای کمک به بازبینی مشاهده است. دامنهٔ مسئله به همین ۱۲ گونه محدود است.

تخصیص فاز اول با بذر ۱۹۳ ثابت ماند. همهٔ عکس‌های یک مشاهده در یک بردار تجمیع شدند. گروه‌های مشاهده‌گر بین هر سه بخش مجزا هستند. بلوک‌های جغرافیایی دودرجه‌ای آزمون از آموزش و اعتبارسنجی جدا هستند. آموزش و اعتبارسنجی می‌توانند بلوک مشترک داشته باشند. این طرح، تعمیم به مشاهده‌گر و بلوک کنارگذاشته‌شده را می‌سنجد.
''', table(['بخش', 'فاز اول', 'مجاز', 'مشاهده‌گر', 'بلوک', 'کمینهٔ نمونهٔ گونه'],
           [[SPLIT_NAMES[r.split], fa(r.phase1), fa(r.eligible), fa(r.observers), fa(r.blocks), fa(r.min_per_class)]
            for r in coverage.itertuples()]),
        r'''
وضعیت ممیزی فاز دوم حفظ شد. یک مشاهدهٔ آموزشی به دلیل تکرار تصویری حذف شد و ۲۹۴ مشاهدهٔ بخش کنارگذاشته‌شده وارد مقایسه نشدند. قبل از آموزش، هم‌ترازی شناسهٔ بردارها، تخصیص ثابت، جدایی مشاهده‌گران و بلوک‌های آزمون و نبود شناسهٔ عکس یا گروه تکراری مشترک کنترل شد.

\subsection*{ورودی و مدل‌ها}
مدل اکثریت پرتکرارترین گونهٔ آموزش را پیشنهاد می‌دهد. احتمال‌های آن همان فراوانی نسبی گونه‌ها در آموزش‌اند. هر مشاهده برای مدل تصویری یک بردار نرمال‌شدهٔ ۵۱۲ بعدی از \lr{ResNet-18} ثابت فاز دوم دارد. مدل‌های تصویری، رگرسیون لجستیک چندکلاسه و رأی یکنواخت نزدیک‌ترین همسایه‌ها با فاصلهٔ کسینوسی‌اند.

مدل فراداده از عرض و طول جغرافیایی و سینوس و کسینوس ماه استفاده می‌کند. میانگین و انحراف معیار فقط از آموزش محاسبه می‌شوند. در مدل ترکیبی، همان بردار تصویر با همین چهار مؤلفهٔ استانداردشده کنار هم قرار می‌گیرند. تقسیم بلوک چهارویژگی بر ۲ اندازهٔ معمول آن را در آموزش با طول واحد بردار تصویر هم‌مقیاس می‌کند. مدل فراداده نیز همین نمایش را می‌گیرد. شناسه‌ها، نام گونه، درجهٔ کیفیت، امتیاز ناهنجاری، و خروجی خوشه‌بندی از ورودی کنار گذاشته شدند.
''']
    c_values = ', '.join(map(str, config['logistic_c']))
    k_values = ', '.join(map(str, config['image_knn_neighbors']))
    best_validation = scores.loc['validation'].macro_f1.idxmax()
    parts += [r'\newpart{۲. تنظیم مدل و نتایج مقایسه}',
              rf'''برای هر رگرسیون لجستیک، مقادیر \lr{{$C \in \{{{c_values}\}}$}} و برای همسایه‌ها مقادیر
\lr{{$k \in \{{{k_values}\}}$}} بررسی شدند. همهٔ نامزدها روی آموزش برازش شدند. بیشترین \lr{{Macro-F1}} اعتبارسنجی معیار انتخاب بود و در تساوی مقدار کوچک‌تر پارامتر انتخاب می‌شد. مدل‌ها پیش از امتیازدهی آزمون ذخیره شدند و برازش دوباره روی ترکیب آموزش و اعتبارسنجی انجام نشد. بهترین امتیاز اعتبارسنجی در میان مدل‌های مقایسه، متعلق به مدل {NAMES[best_validation]} بود.
''']
    params = {'C': 'C', 'n_neighbors': 'k'}
    rows = []
    for model, label in NAMES.items():
        sel = selection.loc[model]
        setting = 'ثابت' if pd.isna(sel.parameter) else rf'\lr{{{params[sel.parameter]}={sel.value:g}}}'
        val, result = scores.loc[('validation', model)], test.loc[model]
        rows.append([label, setting, num(val.macro_f1), num(result.macro_f1),
                     num(result.accuracy), num(result.balanced_accuracy)])
    parts += [table(['مدل', 'تنظیم', 'اف‌یک اعتبارسنجی', 'اف‌یک آزمون', 'دقت آزمون', 'دقت متوازن'], rows),
              r'اف‌یک در جدول‌ها، میانگین سادهٔ اف‌یک ۱۲ گونه است. دقت متوازن همان میانگین بازخوانی گونه‌هاست. بازخوانی، دقت مثبت و اف‌یک به تفکیک گونه و نیز زیان لگاریتمی و امتیاز بریر در جدول‌های همراه آمده‌اند.',
              r'\subsection*{عدم‌قطعیت و پاسخ به پرسش اصلی}']
    pairs = [('fusion_logistic - image_logistic', 'ترکیب منهای تصویر'),
             ('fusion_logistic - metadata_logistic', 'ترکیب منهای فراداده'),
             ('fusion_logistic - image_knn', 'ترکیب منهای همسایهٔ تصویری')]
    rows = []
    for pair, label in pairs:
        result = intervals.loc[pair]
        rows.append([label, num(result.point_macro_f1), num(result.lower_95), num(result.upper_95)])
    parts += [table(['مقایسه', 'اختلاف اف‌یک', 'صدک ۲٫۵', 'صدک ۹۷٫۵'], rows),
              f'''برای هر تکرار، {fa(contrast['n_blocks'])} بلوک آزمون با جایگذاری نمونه‌گیری شد و همهٔ مشاهدات هر بلوک همراه آن وارد شدند. هر دو مدل روی نمونهٔ یکسان مقایسه شدند. از {fa(contrast['requested_draws'])} تکرار، {fa(contrast['valid_draws'])} تکرار هر ۱۲ گونه را داشتند. بازه‌ها مشروط به حضور همهٔ گونه‌ها هستند و تغییرپذیری آموزش مدل را پوشش نمی‌دهند.

امتیاز مدل ترکیبی در آزمون از مدل تصویر کمتر و از فراداده بیشتر بود. بازهٔ اختلاف ترکیب و تصویر صفر را در بر می‌گیرد. در این آزمون، شواهد کافی برای بهبود با افزودن مکان و فصل به تصویر به دست نیامد. فراداده به‌تنهایی اف‌یک کلان ضعیفی داشت. در هر سه لجستیک، بهترین مقدار از میان نامزدها در کران بالای شبکهٔ تنظیم قرار گرفت.
''',
              r'\newpart{۳. عملکرد گونه‌ها و الگوی خطا}']
    rows = []
    for code, a in class_image.iterrows():
        b = class_fusion.loc[code]
        group = 'کم‌نمونه' if a.frequency_group == 'rare' else 'پرتکرارتر'
        rows.append([species_name(a.species_name), group, fa(a.train_support), fa(a.test_support),
                     num(a.recall), num(b.recall), num(a.f1), num(b.f1)])
    parts += [table(['گونه', 'گروه', 'آموزش', 'آزمون', 'بازخوانی تصویر', 'بازخوانی ترکیب', 'اف‌یک تصویر', 'اف‌یک ترکیب'],
                     rows),
              rf'''شش گونه با کمترین شمار در آموزش، پیش از ارزیابی، گروه کم‌نمونه را تشکیل دادند. تساوی با شناسهٔ گونه حل شد.
اف‌یک کلان این گروه برای تصویر {num(test.loc['image_logistic', 'rare_macro_f1'])} و برای ترکیب {num(test.loc['fusion_logistic', 'rare_macro_f1'])} بود. در گروه پرتکرارتر، مقادیر به‌ترتیب {num(test.loc['image_logistic', 'frequent_macro_f1'])} و {num(test.loc['fusion_logistic', 'frequent_macro_f1'])} بودند. در هر گروه، اف‌یک از امتیاز کل گونه‌ها در آزمون محاسبه می‌شود و خطاهای بین دو گروه هم وارد معیار می‌شوند.
''', picture('test_confusion'),
              r'سطر ماتریس گونهٔ واقعی و ستون گونهٔ پیشنهادی است. عدد هر خانه شمار مشاهده‌ها و رنگ، سهم همان خانه از سطر را نشان می‌دهد.']
    mixed = confusion.set_index(['model', 'true_species_id', 'predicted_species_id']).loc[('fusion_logistic', 8021, 8010), 'count']
    counts = examples.groupby('error_type').category_total.first()
    parts += [r'\newpart{۴. کالیبراسیون و اطمینان در خطاها}',
              rf'''اطمینان، بزرگ‌ترین احتمال پیش‌بینی‌شده است. خطای کالیبراسیون \lr{{ECE}} با {fa(config['calibration_bins'])} بازهٔ هم‌عرض، میانگین وزن‌دار قدرمطلق فاصلهٔ اطمینان و نرخ پیش‌بینی درست را اندازه می‌گیرد. «واقعی کم‌نمونه» برای تحلیل پس از دانستن برچسب است. «پیش‌بینی‌شده کم‌نمونه» فقط به خروجی مدل نیاز دارد.
''']
    rows = []
    for model in ('image_logistic', 'fusion_logistic'):
        for cohort, label in COHORTS.items():
            r = calibration.loc[(model, cohort)]
            rows.append([NAMES[model], label, fa(int(r.n)), num(r.mean_confidence),
                         num(r.accuracy), num(r.ece), num(r.mean_error_confidence)])
    parts += [table(['مدل', 'گروه', 'شمار', 'اطمینان', 'دقت', r'\lr{ECE}', 'اطمینان خطاها'], rows),
              picture('test_reliability'),
              r'مساحت نقاط با شمار مشاهده‌های هر بازه افزایش می‌یابد. خط مورب اطمینان برابر با دقت مشاهده‌شده را نشان می‌دهد.',
              r'''مدل ترکیبی در کل آزمون \lr{ECE} کمتری داشت. در مشاهدات با گونهٔ واقعی کم‌نمونه، میانگین اطمینان آن از دقت گروه بالاتر بود. اطمینان خطاهای این گروه نیز برای ترکیب بالاتر از تصویر بود. تغییر جهت شکاف در گروه پیش‌بینی‌شدهٔ کم‌نمونه نشان می‌دهد تعریف گروه در تفسیر کالیبراسیون مهم است. این اندازه‌گیری روی احتمال‌های خام مدل انجام شد و شمار برخی بازه‌ها کوچک است.
''',
              r'\newpart{۵. نمونه‌های شاخص و حدود نتیجه}',
              rf'''مدل ترکیبی {fa(int(counts.get('fusion_corrects_image', 0)))} خطای تصویر را اصلاح کرد و در {fa(int(counts.get('fusion_breaks_image', 0)))} مشاهدهٔ درستِ تصویر، گونه‌ای دیگر پیشنهاد داد.
در ماتریس مدل ترکیبی، {fa(mixed)} مشاهدهٔ \species{{Corvus brachyrhynchos}} به \species{{Corvus corax}} نسبت داده شد. بازخوانی گونهٔ اول از {num(class_image.loc[8021, 'recall'])} در تصویر به {num(class_fusion.loc[8021, 'recall'])} در ترکیب رسید.
''']
    rows = []
    for category, label in ERROR_TYPES.items():
        group = examples.loc[examples.error_type.eq(category)]
        if group.empty:
            continue
        r = group.iloc[0]
        name = lambda code: species_name(class_image.loc[code, 'species_name'])
        rows.append([label, fa(r.representative_photo_id), name(r.species_id),
                     name(r.image_prediction), name(r.fusion_prediction), num(r.fusion_confidence)])
    parts += [table(['الگو', 'شناسهٔ عکس', 'واقعی', 'تصویر', 'ترکیب', 'اطمینان ترکیب'], rows)]
    notes = {
        195102: 'در عکس ۱۹۵۱۰۲، کلاغ تیره در کنار چمن و سایه دیده می‌شود. هر دو مدل گونهٔ کلاغ دیگری را پیشنهاد دادند و دادهٔ مکانی و فصلی همراه با اطمینان بالاتر مدل ترکیبی بود.',
        244379: 'در عکس ۲۴۴۳۷۹، چند پرندهٔ کوچک در برابر آسمان دیده می‌شوند و جزئیات منقار و پرها واضح نیست. مدل تصویر غاز کانادایی پیشنهاد داد و مدل ترکیبی کلاغ را درست تشخیص داد.',
        192127: 'در عکس ۱۹۲۱۲۷، نیم‌رخ کلاغ نسبتاً واضح است. مدل تصویر گونهٔ واقعی را با اطمینان کم پیشنهاد داد. پیش‌بینی مدل ترکیبی به کلاغ دیگر با اطمینان بالاتر تغییر کرد.',
    }
    for photo_id, note in notes.items():
        if examples.representative_photo_id.eq(photo_id).any():
            parts.append(note + '\n')
    parts += [rf'''
\subsection*{{محدودیت‌ها و ملاحظات انتشار}}
نمونه تاریخی، غیرتصادفی و محدود به گونه‌های منتخب است. یک مشاهده‌گر {fa(summary['largest_test_observer_n'])} مشاهدهٔ آزمون را ثبت کرده است. بلوک‌های یک مشاهده‌گر می‌توانند وابسته باشند و بازنمونه‌گیری بلوکی ممکن است عدم‌قطعیت تعمیم به مشاهده‌گران تازه را دست‌کم بگیرد. در کلاس‌های کوچک، تغییر نتیجهٔ چند مشاهده بازخوانی را به‌طور محسوسی جابه‌جا می‌کند. هم‌بستگی مکان، فصل و گونه برای تفسیر عملکرد مفید است و شواهد علّی فراهم نمی‌کند.

شناسهٔ مشاهده‌گر فقط در ممیزی تقسیم به کار رفت. مختصات و شناسهٔ مشاهده‌گر در گزارش و جدول پیش‌بینی‌های فاز سوم منتشر نمی‌شوند. شناسهٔ عکس برای تطبیق نمونه‌ها با انتساب و مجوز ثبت‌شدهٔ فاز دوم آمده است. پیشنهاد مدل برای بازبینی است و دامنهٔ این ارزیابی به تشخیص ۱۲ گونهٔ موجود در داده محدود می‌ماند.

\subsection*{{بازتولید}}
فرمان \tech{{python -m src.phase3}} مدل‌ها، جداول و نمودارها را از بردارهای ثابت فاز دوم می‌سازد. تنظیمات در \tech{{configs/phase3_config.yaml}} و چکیدهٔ ورودی‌ها، نسخهٔ محیط و جست‌وجوی کامل پارامترها در \tech{{reports/phase3/}} قرار دارند. فایل‌های \tech{{test_error_examples.csv}} و \tech{{photo_attribution.csv}} فاز دوم امکان تطبیق سه نمونهٔ بالا با عکس و مجوز اصلی را فراهم می‌کنند.
\end{{document}}''']
    (ROOT / 'reports/phase3.tex').write_text('\n'.join(parts) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
