"""Scientifically accurate 38-class plant pathology monograph database.

Covers every class emitted by the pretrained PlantVillage MobileNetV2 ONNX model
(`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`), including
bacterial, fungal, oomycete (water mold), viral, pest/mite, and healthy states.
"""

from __future__ import annotations

from typing import Any


def _entry(
    crop: str,
    disease: str,
    pathogen_type: str,
    scientific_name: str,
    severity: str,
    summary: str,
    causes: list[str],
    symptoms: list[str],
    prevention: list[str],
    treatments_organic: list[str],
    treatments_chemical: list[str],
    resistant_varieties: list[str],
    favorable_weather: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "crop_name": crop,
        "disease_name": disease,
        "pathogen_type": pathogen_type,
        "scientific_name": scientific_name,
        "severity": severity,
        "is_healthy": pathogen_type == "Healthy",
        "summary": summary,
        "causes": causes,
        "symptoms": symptoms,
        "prevention": prevention,
        "treatments_organic": treatments_organic,
        "treatments_chemical": treatments_chemical,
        "resistant_varieties": resistant_varieties,
        "favorable_weather": favorable_weather,
    }


DISEASE_DB: dict[str, dict[str, Any]] = {
    "Apple___Apple_scab": _entry(
        "Apple",
        "Apple Scab",
        "Fungal",
        "Venturia inaequalis",
        "High",
        "A destructive spring fungal disease causing velvety olive-brown lesions on apple leaves and corky, deformed scabs on fruit.",
        [
            "Overwintering fungal fruiting bodies (pseudothecia) in fallen apple leaves release ascospores during spring rains.",
            "Prolonged leaf wetness (6–9+ hours) at cool-to-mild temperatures accelerates spore germination.",
            "Dense, unpruned canopies trap moisture and slow leaf drying after dew or rain.",
        ],
        [
            "Olive-green to dark velvety circular spots on upper and lower leaf surfaces.",
            "Infected young leaves pucker, twist, turn yellow, and drop prematurely.",
            "Dark, scaly, cracked scabs on developing fruit that reduce marketability and storage life.",
        ],
        [
            "Rake, shred, or compost fallen leaves in autumn to destroy overwintering inoculum.",
            "Prune trees annually for open airflow and fast canopy drying.",
            "Avoid overhead irrigation; water at the root zone in the morning.",
            "Plant scab-resistant cultivars carrying the Vf resistance gene.",
        ],
        [
            "Apply micronized wettable sulfur or lime-sulfur sprays at green tip through petal fall (check sulfur sensitivity).",
            "Use potassium bicarbonate (Kaligreen) or neem-oil horticultural sprays for mild early infections.",
            "Apply 5% urea foliar spray at leaf drop in autumn to speed leaf decomposition and reduce spring spores.",
        ],
        [
            "Protectant fungicides: Captan or Mancozeb applied from green tip to first cover spray.",
            "Systemic/curative options (rotate modes of action): Myclobutanil (FRAC 3), Difenoconazole, or Cyprodinil (FRAC 9).",
            "Always follow local pre-harvest interval (PHI) and label safety guidelines.",
        ],
        ["Liberty", "Enterprise", "GoldRush", "Pristine", "William's Pride"],
        {"temp_min": 10, "temp_max": 24, "humidity_min": 75, "note": "Cool, rainy spring weather with prolonged leaf wetness."},
    ),
    "Apple___Black_rot": _entry(
        "Apple",
        "Apple Black Rot (Frogeye Leaf Spot)",
        "Fungal",
        "Botryosphaeria obtusa",
        "High",
        "A fungal pathogen infecting leaves, bark cankers, and ripening fruit—producing distinctive concentric 'frogeye' leaf spots and firm dark fruit rot.",
        [
            "Overwinters in dead wood, bark cankers, pruning stubs, and mummified fruit left on trees.",
            "Warm, humid conditions during bloom and mid-summer trigger spore release via rain splash.",
            "Wounds from insects, hail, sunscald, or improper pruning create direct entry points.",
        ],
        [
            "Small purple leaf flecks expanding into tan-centered spots with purple margins ('frogeye' appearance).",
            "Firm brown-to-black rot on fruit starting near the calyx end with alternating concentric rings.",
            "Reddish-brown sunken cankers on limbs and twigs with peeling bark.",
        ],
        [
            "Prune out dead branches, fire-blight wood, and cankers at least 15 cm below visible margins.",
            "Remove and destroy all mummified apples hanging on trees or lying on the orchard floor.",
            "Sanitize pruning shears with 70% isopropyl alcohol or 10% bleach between cuts.",
        ],
        [
            "Copper octanoate (liquid copper) or Bordeaux mixture during dormant/delayed-dormant stages.",
            "Bacillus subtilis bio-fungicide sprays during early cover intervals for mild suppression.",
            "Maintain tree vigor with balanced compost nutrition and proper fruit thinning.",
        ],
        [
            "Captan or Thiophanate-methyl (FRAC 1) during bloom through harvest cover sprays.",
            "Strobilurins such as Pyraclostrobin or Trifloxystrobin (FRAC 11) rotated with Captan to prevent resistance.",
            "Manage codling moth and orchard pests to prevent wound entry.",
        ],
        ["Honeycrisp (moderate tolerance)", "Liberty", "Enterprise", "Starkrimson (avoid stress)"],
        {"temp_min": 20, "temp_max": 30, "humidity_min": 70, "note": "Warm, humid days with frequent rain splash."},
    ),
    "Apple___Cedar_apple_rust": _entry(
        "Apple",
        "Cedar Apple Rust",
        "Fungal",
        "Gymnosporangium juniperi-virginianae",
        "Moderate",
        "A heteroecious fungal disease requiring both apple trees and eastern red cedar/juniper hosts to complete its life cycle, creating bright yellow-orange leaf spots.",
        [
            "Spore-producing gelatinous orange horns (telia) erupt on juniper/cedar galls during warm spring rains.",
            "Windborne basidiospores travel up to 2–3 km to infect young expanding apple leaves and fruit.",
        ],
        [
            "Bright yellow to glowing orange circular spots on upper leaf surfaces, often ringed with red.",
            "Tiny dark fruiting dots (pycnia) inside leaf spots, followed by tubular projections underneath.",
            "Severe defoliation weakens trees and causes distorted, stunted fruit.",
        ],
        [
            "Remove wild eastern red cedar or ornamental junipers within 300–500 m of the orchard where practical.",
            "Inspect nearby junipers in late winter and prune out brown woody galls before spring rains.",
            "Choose genetically resistant apple cultivars.",
        ],
        [
            "Preventative sulfur or fixed copper sprays timed when nearby cedar galls swell with orange horns.",
            "Neem oil applied preventatively on young foliage before rain events.",
        ],
        [
            "DMI fungicides: Myclobutanil (Immunox/Rally) or Fenbuconazole applied at pink bud, bloom, and petal fall.",
            "Protectants such as Mancozeb or Ziram used in rotation prior to rain events.",
        ],
        ["Freedom", "Liberty", "Redfree", "Williams' Pride", "Enterprise"],
        {"temp_min": 12, "temp_max": 24, "humidity_min": 80, "note": "Warm spring rains activate gelatinous cedar galls."},
    ),
    "Apple___healthy": _entry(
        "Apple",
        "Healthy Apple Foliage",
        "Healthy",
        "None detected",
        "None",
        "Leaves appear vigorous, uniformly green, and free from visible fungal, bacterial, or viral lesions.",
        ["No disease pathogen detected in the submitted image."],
        ["Uniform green coloration, smooth leaf margins, intact lamina without spots, rust, or powdery coating."],
        [
            "Continue annual dormant pruning for airflow and balanced light penetration.",
            "Apply organic mulch around the drip line (keep mulch away from trunk flare).",
            "Monitor weekly during wet spring weather for early scab or pest signs.",
        ],
        ["Maintain soil health with compost, seaweed extract, and beneficial mycorrhizal fungi."],
        ["No chemical treatment required. Avoid unnecessary preventative fungicide sprays."],
        ["Liberty", "Honeycrisp", "Gala", "Enterprise", "GoldRush"],
    ),
    "Blueberry___healthy": _entry(
        "Blueberry",
        "Healthy Blueberry Foliage",
        "Healthy",
        "None detected",
        "None",
        "Healthy blueberry leaves with balanced chlorophyll and no visible blight, rust, or scorch symptoms.",
        ["No disease pathogen detected in the submitted image."],
        ["Smooth elliptical green leaves free from necrosis, spots, or powdery mildew."],
        [
            "Maintain acidic soil pH between 4.5 and 5.2 for optimal nutrient uptake.",
            "Use pine-bark mulch and consistent drip irrigation.",
            "Ensure good air circulation and remove spent canes after harvest.",
        ],
        ["Top-dress with aged pine bark and elemental sulfur only if soil pH rises above 5.2."],
        ["No treatment needed."],
        ["Duke", "Bluecrop", "Patriot", "Elliott", "Legacy"],
    ),
    "Cherry_(including_sour)___Powdery_mildew": _entry(
        "Cherry",
        "Cherry Powdery Mildew",
        "Fungal",
        "Podosphaera clandestina",
        "Moderate",
        "A foliar and fruit fungal disease forming white talc-like powdery patches on young cherry shoots, leaves, and ripening cherries.",
        [
            "Overwinters in dormant cherry buds and fallen leaves (chasmothecia).",
            "Thrives in warm, dry days paired with cool, humid nights—does NOT require free rain on leaves.",
            "Excessive nitrogen fertilizer produces lush tender shoots highly susceptible to infection.",
        ],
        [
            "White, dusty powdery fungal coating on leaf undersides, expanding to upper surfaces.",
            "Upward leaf curling, puckering, blistering, and stunted shoot tips.",
            "Sunken white-powdery patches on fruit leading to secondary cracking and decay.",
        ],
        [
            "Avoid excessive nitrogen fertilization and heavy late-season pruning that stimulates soft shoots.",
            "Prune interior water sprouts to increase sunlight and airflow.",
            "Irrigate in the morning and avoid overhead misting during evening hours.",
        ],
        [
            "Potassium bicarbonate or baking-soda-plus-horticultural-oil spray (check phytotoxicity on hot days).",
            "Wettable sulfur sprays (do not apply above 32°C or within 2 weeks of oil sprays).",
            "Neem oil or Bacillus pumilus bio-fungicide for preventative suppression.",
        ],
        [
            "Myclobutanil, Triflumizole (FRAC 3), or Quinoxyfen (FRAC 13) rotated across applications.",
            "Boscalid + Pyraclostrobin (Pristine) for dual-mode protection during high-pressure seasons.",
        ],
        ["Rainier (higher tolerance)", "Regina", "Sweetheart", "Lapins"],
        {"temp_min": 18, "temp_max": 28, "humidity_min": 55, "note": "Warm days and humid nights without heavy rain favor mildew."},
    ),
    "Cherry_(including_sour)___healthy": _entry(
        "Cherry",
        "Healthy Cherry Foliage",
        "Healthy",
        "None detected",
        "None",
        "Cherry foliage shows healthy coloration and structure with no visible powdery mildew or leaf spot.",
        ["No disease pathogen detected."],
        ["Vibrant green serrated leaves free of powdery coating, curling, or shot-hole lesions."],
        [
            "Maintain balanced fertilization (avoid excessive nitrogen).",
            "Prune in dry summer weather after harvest to minimize bacterial canker risk.",
            "Ensure well-drained loamy soil.",
        ],
        ["Mulch lightly with compost and apply dormant horticultural oil if scale/aphid history exists."],
        ["No chemical treatment needed."],
        ["Bing", "Lapins", "Sweetheart", "Montmorency", "Regina"],
    ),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": _entry(
        "Corn (Maize)",
        "Gray Leaf Spot (Cercospora Leaf Spot)",
        "Fungal",
        "Cercospora zeae-maydis",
        "High",
        "One of the most yield-limiting foliar fungal diseases of maize worldwide, causing rectangular tan-to-gray lesions bounded strictly by leaf veins.",
        [
            "Overwinters in corn residue on the soil surface, making continuous corn and no-till high risk.",
            "Warm, humid weather with prolonged morning dew and frequent fog/rain triggers rapid spore cycles.",
        ],
        [
            "Early pinpoint lesions with yellow halos developing into long, narrow rectangular gray-tan streaks.",
            "Lesions run parallel and are sharply constrained by leaf veins.",
            "Severe blighting coalesces across upper leaves, causing premature stalk lodging and grain yield loss.",
        ],
        [
            "Rotate corn with non-host crops (soybean, wheat, alfalfa, pulses) for at least 1–2 years.",
            "Incorporate or manage infected crop debris to speed decomposition.",
            "Select high-resistance maize hybrids tailored to your region.",
        ],
        [
            "Apply Trichoderma-based residue decomposer amendments to accelerate stubble breakdown.",
            "Promote wide row spacing and airflow; maintain optimal potassium fertility.",
        ],
        [
            "Triazole + Strobilurin foliar fungicides (e.g., Azoxystrobin + Propiconazole, Pyraclostrobin, or Trifloxystrobin) applied at VT/R1 tasseling if lesions reach the ear leaf.",
            "Scout before spraying; treatment pays best on susceptible hybrids under high humidity.",
        ],
        ["Pioneer P1197AM (tolerant)", "DKC62-08", "Syngenta NK1082", "Local GLS-rated hybrids"],
        {"temp_min": 22, "temp_max": 30, "humidity_min": 80, "note": "Extended warm dew, fog, and >80% humidity drive severe outbreaks."},
    ),
    "Corn_(maize)___Common_rust_": _entry(
        "Corn (Maize)",
        "Corn Common Rust",
        "Fungal",
        "Puccinia sorghi",
        "Moderate",
        "A windborne fungal rust producing elongated cinnamon-brown pustules on both upper and lower maize leaf surfaces.",
        [
            "Spores (urediniospores) blow northward each season from subtropical/tropical regions on prevailing winds.",
            "Cool-to-moderate temperatures with heavy dew or light rain strongly favor spore germination.",
        ],
        [
            "Scattered small flecks that erupt into raised cinnamon-brown pustules on both leaf sides.",
            "Pustules darken to brownish-black as teliospores form later in the season.",
            "Leaves turn yellow and dry prematurely under severe pustule density.",
        ],
        [
            "Plant rust-resistant sweet corn and field maize hybrids.",
            "Plant early to avoid peak mid-summer spore loads arriving on wind currents.",
        ],
        [
            "Sulfur dusting or neem oil sprays can suppress mild outbreaks in small sweet-corn gardens.",
            "Maintain strong nitrogen-potassium balance so plants tolerate minor leaf loss.",
        ],
        [
            "Protectant fungicides (Mancozeb, Chlorothalonil) for sweet corn when pustules appear before silking.",
            "Foliar fungicides containing Azoxystrobin, Propiconazole, or Pyraclostrobin for high-value seed/sweet corn.",
        ],
        ["Sweet corn Rp1-D resistant hybrids", "Pioneer P0589", "NK0962", "Bicolor rust-resistant varieties"],
        {"temp_min": 16, "temp_max": 25, "humidity_min": 75, "note": "Cool, dewy mornings and mild days accelerate rust pustule spread."},
    ),
    "Corn_(maize)___Northern_Leaf_Blight": _entry(
        "Corn (Maize)",
        "Northern Corn Leaf Blight",
        "Fungal",
        "Exserohilum turcicum (Setosphaeria turcica)",
        "High",
        "A major foliar fungal blight causing large, distinctive cigar-shaped grayish-green to tan lesions across maize canopies.",
        [
            "Fungus survives winter in infected corn leaves and stalks left on the soil surface.",
            "Moderate temperatures with heavy dew, fog, or prolonged overcast wet periods drive epidemic spread.",
        ],
        [
            "Long, elliptical 'cigar-shaped' lesions (2.5–15 cm) starting on lower leaves and climbing upward.",
            "Lesions begin grayish-green and mature to pale tan with dark olive-black spore fuzz during humidity.",
            "Severe loss of photosynthetic leaf area during grain fill causes lightweight ears and stalk rot.",
        ],
        [
            "Practice 1–2 year crop rotation away from maize.",
            "Plant resistant hybrids carrying Ht1/Ht2/Ht3 or strong polygenic tolerance.",
            "Manage crop residue with conservation tillage where erosion permits.",
        ],
        [
            "Bacillus amyloliquefaciens or Trichoderma harzianum bio-fungicide sprays at early lesion detection.",
            "Avoid excessive overhead watering in small-plot sweet corn.",
        ],
        [
            "Foliar fungicides (Azoxystrobin, Pyraclostrobin, Propiconazole, or Prothioconazole) timed at tasseling (VT) to early silking (R1).",
            "Alternate FRAC 3 and FRAC 11 chemistries to prevent resistance.",
        ],
        ["Ht-gene resistant hybrids", "DKC59-82RIB", "Pioneer P0843AM", "Local NCLB-tolerant maize"],
        {"temp_min": 18, "temp_max": 27, "humidity_min": 78, "note": "Moderate temperatures with heavy dew (6–18 hrs leaf wetness)."},
    ),
    "Corn_(maize)___healthy": _entry(
        "Corn (Maize)",
        "Healthy Corn (Maize) Foliage",
        "Healthy",
        "None detected",
        "None",
        "Maize leaf shows strong green vigor without gray leaf spot, rust pustules, or cigar-shaped blight lesions.",
        ["No disease pathogen detected."],
        ["Clean, unbroken green leaf blade with parallel venation and no necrotic streaking."],
        [
            "Maintain recommended nitrogen split-application and adequate potassium.",
            "Scout lower leaves at V8–VT growth stages for early fungal spotting.",
            "Rotate annually with legumes such as soybean or cowpea.",
        ],
        ["Integrate cover crops (clover, vetch) to improve soil structure and microbial health."],
        ["No treatment required."],
        ["Regional high-yield GLS/NCLB-tolerant hybrids"],
    ),
    "Grape___Black_rot": _entry(
        "Grape",
        "Grape Black Rot",
        "Fungal",
        "Guignardia bidwellii",
        "Critical",
        "A devastating fungal disease of grapes that spots leaves and rapidly converts whole grape clusters into hard, shriveled black 'mummies'.",
        [
            "Overwinters in shriveled mummified berries on the vine or vineyard floor and in cane lesions.",
            "Warm, rainy spring weather launches ascospores from mummies directly onto new shoots and young berries.",
        ],
        [
            "Circular reddish-brown leaf lesions ringed by a dark brown border and tiny black fruiting dots (pycnidia).",
            "Young berries develop pale soft spots that collapse within days into wrinkled blue-black mummies.",
            "Elongated sunken dark lesions on petioles, tendrils, and green shoots.",
        ],
        [
            "Remove and bury/burn all mummified clusters during dormant winter pruning.",
            "Train vines on a trellis with good shoot positioning and leaf pulling around the fruit zone.",
            "Keep weeds cleared under the trellis to improve air movement.",
        ],
        [
            "Liquid copper soap or Bordeaux mixture (protectant only; apply before rain events).",
            "Wettable sulfur helps suppress early spores (note: avoid on sulfur-sensitive hybrids like Concord).",
        ],
        [
            "Myclobutanil (FRAC 3) or Tebuconazole from pre-bloom through 4 weeks post-bloom (critical window!).",
            "Mancozeb or Captan protectants rotated with systemic FRAC 11 strobilurins.",
        ],
        ["Concord (moderate)", "Norton", "Cayuga White", "Vidal Blanc", "Chambourcin"],
        {"temp_min": 20, "temp_max": 32, "humidity_min": 75, "note": "Warm spring rains cause explosive infection of young berries."},
    ),
    "Grape___Esca_(Black_Measles)": _entry(
        "Grape",
        "Grape Esca (Black Measles)",
        "Fungal",
        "Phaeomoniella chlamydospora / Phaeoacremonium spp.",
        "Critical",
        "A complex fungal trunk disease obstructing vascular water flow in grapevines, producing dramatic 'tiger-stripe' foliar necrosis and speckled berries.",
        [
            "Wood-decay fungi invade vines primarily through large pruning wounds during wet winter weather.",
            "Internal vascular necrosis builds up over years and worsens during hot, drought-stressed summers.",
        ],
        [
            "Classic 'tiger-stripe' leaf markings: yellow (white grapes) or crimson (red grapes) bands between green veins that turn necrotic.",
            "Tiny dark purplish-brown speckles ('black measles') on berry skins.",
            "Cross-section of trunk wood reveals dark tar-like dots or spongy white rot; sudden vine collapse ('apoplexy') in hot weather.",
        ],
        [
            "Prune late in winter during dry weather (never before predicted rain) to speed wound healing.",
            "Perform double pruning and protect large pruning wounds with sealing paste or Trichoderma biopaste.",
            "Remove severely infected trunks/dead wood and burn/dispose far from the vineyard.",
        ],
        [
            "Apply Trichoderma atroviride (e.g., Esquive / Vintec) wound protectant immediately after pruning.",
            "Reduce vine heat/drought stress with mulching and precision drip irrigation.",
        ],
        [
            "No fully curative synthetic fungicide exists for established trunk infection; focus on wound sealing (e.g., Thiophanate-methyl paint on large fresh cuts where registered).",
            "Trunk renewal (re-training a healthy sucker from below infected wood) is the best long-term management.",
        ],
        ["Merlot (less severe than Cabernet)", "Pinot Noir (moderate)", "Vitis labrusca hybrids (generally more tolerant)"],
        {"temp_min": 24, "temp_max": 36, "humidity_min": 45, "note": "Symptoms flare sharply during hot, dry midsummer stress after wet winters."},
    ),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": _entry(
        "Grape",
        "Grape Leaf Blight (Isariopsis Leaf Spot)",
        "Fungal",
        "Pseudocercospora vitis (Isariopsis cladosporioides)",
        "Moderate",
        "A late-season foliar fungal disease creating irregular dark-brown blotches that reduce vine photosynthesis and weaken overwintering buds.",
        [
            "Fungus survives in fallen infected grape leaves and vineyard litter.",
            "Warm, humid late-summer weather and frequent dew promote secondary leaf infections.",
        ],
        [
            "Angular dark-brown to black lesions scattered on older, mature leaves.",
            "Affected tissue turns brittle with faint reddish/yellow halos, leading to premature leaf drop.",
            "Rarely infects fruit directly, but weakens carbohydrate storage for next season.",
        ],
        [
            "Collect and remove fallen vineyard leaves at the end of the season.",
            "Maintain open canopy pruning and avoid excessive overhead watering.",
        ],
        [
            "Copper hydroxide or Bordeaux mixture sprays applied after mid-summer rains.",
            "Bio-fungicides based on Bacillus subtilis help suppress leaf-spotting fungi.",
        ],
        [
            "Protectant sprays: Mancozeb, Ziram, or Captan in rotation with strobilurins (Azoxystrobin).",
            "Usually controlled automatically within standard Black Rot / Downy Mildew spray schedules.",
        ],
        ["Muscadine varieties", "Vidal Blanc", "Seyval Blanc", "Norton"],
        {"temp_min": 22, "temp_max": 32, "humidity_min": 70, "note": "Warm, humid late-summer conditions with poor canopy airflow."},
    ),
    "Grape___healthy": _entry(
        "Grape",
        "Healthy Grape Foliage",
        "Healthy",
        "None detected",
        "None",
        "Grapevine leaf is healthy, vigorous, and free from black rot spots, tiger-striping, or dark blight blotches.",
        ["No disease pathogen detected."],
        ["Clean lobed green leaf with healthy sheen and intact margins."],
        [
            "Continue balanced trellis training, lateral shoot thinning, and morning drip watering.",
            "Protect fresh winter pruning cuts with Trichoderma paste on dry days.",
            "Monitor lower leaves weekly after rain events.",
        ],
        ["Use compost mulch and maintain soil pH 6.0–6.8."],
        ["No treatment needed."],
        ["Norton", "Cayuga White", "Vidal Blanc", "Concord"],
    ),
    "Orange___Haunglongbing_(Citrus_greening)": _entry(
        "Orange / Citrus",
        "Huanglongbing (Citrus Greening / HLB)",
        "Bacterial",
        "Candidatus Liberibacter asiaticus",
        "Critical",
        "The most devastating bacterial disease of citrus worldwide—spread by the Asian Citrus Psyllid—causing asymmetric blotchy leaf yellowing, bitter misshapen fruit, and tree decline.",
        [
            "Caused by phloem-limited bacteria injected directly into citrus sap by the Asian Citrus Psyllid (Diaphorina citri).",
            "Also transmitted by grafting infected budwood from uncertified nurseries.",
        ],
        [
            "Asymmetric 'blotchy mottle' yellowing on leaves (unlike symmetric zinc/iron deficiency).",
            "Yellow shoots ('dragon shoots') emerging against an otherwise green canopy.",
            "Small, lopsided fruit that remain green at the stylar end with bitter, salty juice and aborted seeds.",
        ],
        [
            "ALWAYS purchase certified disease-free citrus nursery stock from screened greenhouses.",
            "Scout young leaf flushes closely for Asian Citrus Psyllids (tiny brown angled insects) and waxy white nymph tubes.",
            "Remove and destroy confirmed infected trees immediately in accordance with local agricultural extension laws.",
        ],
        [
            "Release beneficial parasitoids (Tamarixia radiata) and encourage lady beetles/lacewings to control psyllids.",
            "Apply horticultural mineral oil or neem oil to flush tips to disrupt psyllid egg-laying.",
            "Enhanced foliar micronutrient nutrition (zinc, manganese, boron, iron) can temporarily sustain vigor.",
        ],
        [
            "No chemical cure completely eliminates HLB bacteria inside field trees.",
            "Control the psyllid vector using targeted systemic/contact insecticides (e.g., Imidacloprid soil drench for young trees, Spinetoram/Abamectin foliar sprays rotated carefully).",
            "Contact local agricultural authorities immediately if HLB is suspected in a quarantine zone.",
        ],
        ["Sugar Belle (tolerant mandarin)", "US-942 rootstock (higher tolerance)", "LB8-9 hybrid", "Finger Lime (tolerant)"],
        {"temp_min": 22, "temp_max": 34, "humidity_min": 55, "note": "Warm subtropical weather drives rapid Asian Citrus Psyllid breeding on new flushes."},
    ),
    "Peach___Bacterial_spot": _entry(
        "Peach",
        "Peach Bacterial Spot",
        "Bacterial",
        "Xanthomonas arboricola pv. pruni",
        "High",
        "A destructive bacterial disease of stone fruits causing angular water-soaked leaf spots that drop out as 'shot-holes', plus pitted dark fruit lesions.",
        [
            "Bacteria overwinter in twig cankers and bud scales, oozing out during warm spring rains.",
            "Wind-driven rain and sandy blowing grit create micro-wounds that let bacteria enter leaves and fruit.",
        ],
        [
            "Small water-soaked angular leaf spots turning purplish-brown and dropping out to leave ragged 'shot-holes'.",
            "Severe yellowing and heavy premature defoliation during wet summers.",
            "Sunken dark, cracked spots and gum oozing on ripening peach skin.",
        ],
        [
            "Plant bacterial-spot-resistant peach cultivars, especially on sandy or windy sites.",
            "Establish windbreaks to reduce blowing sand injury to foliage.",
            "Maintain moderate tree vigor; avoid over-fertilizing with nitrogen.",
        ],
        [
            "Low-rate copper sprays during dormancy and delayed-dormant stages (caution: high copper injures peach leaves after bloom).",
            "Bacillus subtilis or Serenade bio-bactericide may provide modest suppression.",
        ],
        [
            "Oxytetracycline (Mycoshield/FireLine) applied at shuck-split through cover intervals during wet risk windows.",
            "Follow strict resistance rotation and PHI labeling.",
        ],
        ["Contender", "Redhaven", "Bounty", "Reliance", "Winblo"],
        {"temp_min": 20, "temp_max": 30, "humidity_min": 75, "note": "Warm, windy rainstorms spread bacterial ooze rapidly."},
    ),
    "Peach___healthy": _entry(
        "Peach",
        "Healthy Peach Foliage",
        "Healthy",
        "None detected",
        "None",
        "Lance-shaped peach leaves appear vigorous and clean, free from bacterial shot-hole spotting or leaf curl.",
        ["No disease pathogen detected."],
        ["Smooth, healthy green lanceolate leaves without angular necrosis or puckering."],
        [
            "Prune to an open-vase shape for maximum sunlight and rapid drying.",
            "Avoid overhead irrigation and apply compost mulch in spring.",
            "Apply dormant copper after leaf drop only if leaf-curl history exists.",
        ],
        ["Maintain balanced potassium and calcium nutrition for strong fruit skin."],
        ["No treatment needed."],
        ["Contender", "Redhaven", "Elberta", "Belle of Georgia"],
    ),
    "Pepper,_bell___Bacterial_spot": _entry(
        "Bell Pepper",
        "Pepper Bacterial Spot",
        "Bacterial",
        "Xanthomonas euvesicatoria / X. perforans",
        "High",
        "A common, aggressive bacterial disease of sweet and chili peppers causing greasy dark spots, severe yellowing, and rapid leaf drop.",
        [
            "Bacteria ride on contaminated seeds, infected transplants, and volunteer nightshade weeds.",
            "Warm temperatures, high humidity, heavy dew, and splashing rain/overhead watering trigger explosive spread.",
        ],
        [
            "Small dark-green water-soaked spots turning dark brown to black with slight yellow halos.",
            "Heavy spotting causes leaves to turn bright yellow and drop off, exposing peppers to sunscald.",
            "Raised, corky scab-like lesions on green and ripe pepper fruits.",
        ],
        [
            "Use certified pathogen-free seed (or hot-water treated seed at 50°C for 25 minutes).",
            "Rotate peppers and tomatoes out of the bed for at least 2–3 years.",
            "Use drip irrigation and mulch to eliminate soil splash; NEVER handle wet plants.",
        ],
        [
            "Fixed copper bactericide (copper octanoate/hydroxide) tank-mixed with biological Bacillus amyloliquefaciens.",
            "Remove and bag heavily infected lower leaves and entire collapsed plants (do NOT compost).",
        ],
        [
            "Copper hydroxide + Mancozeb (reduces copper-resistant Xanthomonas efficacy issues; follow label).",
            "Acibenzolar-S-methyl (Actigard) plant defense activator in commercial rotations.",
        ],
        ["Aristotle X3R (Xcv 1-3, 7-8)", "Revolution", "Playmaker", "Currier", "Red Knight"],
        {"temp_min": 24, "temp_max": 32, "humidity_min": 78, "note": "Hot, humid, rainy weather with splashing water fuels rapid spread."},
    ),
    "Pepper,_bell___healthy": _entry(
        "Bell Pepper",
        "Healthy Bell Pepper Foliage",
        "Healthy",
        "None detected",
        "None",
        "Bell pepper leaves look glossy, turgid, and clean with no water-soaked bacterial lesions.",
        ["No disease pathogen detected."],
        ["Smooth, vibrant green leaves with intact margins and balanced leaf sheen."],
        [
            "Water at the soil line using drip lines and organic straw mulch.",
            "Space plants 45–60 cm apart for airflow.",
            "Rotate away from tomatoes, eggplants, and potatoes next season.",
        ],
        ["Side-dress with balanced compost and calcium to guard against blossom-end rot."],
        ["No treatment needed."],
        ["Aristotle", "California Wonder", "King of the North", "Red Knight"],
    ),
    "Potato___Early_blight": _entry(
        "Potato",
        "Potato Early Blight",
        "Fungal",
        "Alternaria solani",
        "High",
        "A widespread fungal disease producing characteristic dark 'bullseye' concentric-ring lesions on older potato leaves, gradually cutting tuber yield.",
        [
            "Overwinters in infected potato tubers, crop residue, and volunteer nightshade plants.",
            "Warm days alternating with humid dewy nights, plus plant stress (nitrogen deficiency, drought), accelerate spread.",
        ],
        [
            "Small dark brown spots enlarging into crisp lesions with concentric target-like rings ('bullseye').",
            "Surrounding leaf tissue yellows and drops off from the bottom of the plant upward.",
            "Dark, sunken, dry corky lesions on stored potato tubers.",
        ],
        [
            "Plant certified disease-free seed potatoes.",
            "Maintain a 3-year rotation out of Solanaceae (potato, tomato, eggplant).",
            "Maintain even soil moisture and adequate nitrogen/potassium fertility to keep foliage vigorous.",
        ],
        [
            "Copper octanoate or Bacillus subtilis (Serenade) bio-fungicide applied every 7 days at first sign.",
            "Remove heavily spotted lower foliage and mulch beds with straw to limit spore splash.",
        ],
        [
            "Protectants: Chlorothalonil or Mancozeb on a 7–10 day preventative schedule.",
            "Targeted fungicides: Azoxystrobin (FRAC 11), Boscalid (FRAC 7), or Difenoconazole (FRAC 3) rotated carefully.",
        ],
        ["Defender", "Kennebec (moderate)", "Ranger Russet", "Elba", "Sarpo Mira"],
        {"temp_min": 24, "temp_max": 30, "humidity_min": 65, "note": "Warm alternating wet-dry cycles and stressed aging foliage."},
    ),
    "Potato___Late_blight": _entry(
        "Potato",
        "Potato Late Blight",
        "Oomycete",
        "Phytophthora infestans",
        "Critical",
        "The historic water-mold pathogen behind the Irish Potato Famine—capable of collapsing an entire field of potatoes in days during cool, wet weather.",
        [
            "Survives inside infected seed tubers, cull piles, and volunteer potato plants.",
            "Airborne sporangia spread kilometers on overcast wind currents during cool, humid rain events.",
        ],
        [
            "Large, irregular water-soaked dark green/brown patches on leaf margins and tips.",
            "Delicate white downy mildew fuzz appears on the leaf underside around lesion borders in morning humidity.",
            "Fast blackening of stems, foul rotting odor, and reddish-brown firm rot beneath tuber skins.",
        ],
        [
            "Use strictly certified blight-free seed tubers and destroy all cull piles immediately.",
            "Hill soil well over tubers so spores cannot wash down onto developing potatoes.",
            "Space rows generously and avoid overhead irrigation in late afternoon/evening.",
        ],
        [
            "Fixed copper sprays (Bordeaux mixture or copper hydroxide) applied strictly BEFORE wet weather arrives.",
            "Immediately bag and remove infected vines; mow/destroy foliage 2 weeks before harvest so spores don't infect tubers.",
        ],
        [
            "Targeted oomycete fungicides: Cymoxanil, Mandipropamid (Revus), Fluopicolide, or Dimethomorph.",
            "Protectants: Chlorothalonil or Mancozeb rotated with systemic FRAC 40/43 chemistries.",
        ],
        ["Sarpo Mira", "Kufri Himalini", "Defender", "Elba", "Jacqueline Lee"],
        {"temp_min": 12, "temp_max": 22, "humidity_min": 85, "note": "CRITICAL RISK in cool (12–22°C), misty, wet weather above 85% humidity."},
    ),
    "Potato___healthy": _entry(
        "Potato",
        "Healthy Potato Foliage",
        "Healthy",
        "None detected",
        "None",
        "Potato leaflets look vigorous and uniformly green with no concentric early-blight spots or water-soaked late-blight lesions.",
        ["No disease pathogen detected."],
        ["Full green compound leaves free from dark margins, yellowing halos, or white underside fuzz."],
        [
            "Keep tubers deeply hilled and shielded from sunlight.",
            "Monitor lower leaves especially during cool, foggy weather.",
            "Rotate beds away from tomatoes and peppers for 3 years.",
        ],
        ["Maintain even drip irrigation and mulch with clean straw."],
        ["No treatment required."],
        ["Sarpo Mira", "Yukon Gold", "Kennebec", "Kufri Jyoti"],
    ),
    "Raspberry___healthy": _entry(
        "Raspberry",
        "Healthy Raspberry Foliage",
        "Healthy",
        "None detected",
        "None",
        "Raspberry leaves appear healthy and clean with no visible blight, rust, or viral mosaic mottling.",
        ["No disease pathogen detected."],
        ["Healthy green serrated leaflets with clean veins and no spots or curling."],
        [
            "Remove spent fruiting canes (floricanes) right after harvest.",
            "Train canes onto a narrow trellis row for strong air movement.",
            "Use drip irrigation and maintain well-drained soil.",
        ],
        ["Top-dress with aged compost each spring and avoid excess nitrogen."],
        ["No treatment needed."],
        ["Heritage", "Caroline", "Prelude", "Encore"],
    ),
    "Soybean___healthy": _entry(
        "Soybean",
        "Healthy Soybean Foliage",
        "Healthy",
        "None detected",
        "None",
        "Soybean trifoliate leaves show robust green health with no fungal leaf spots, blight, or rust.",
        ["No disease pathogen detected."],
        ["Clean broad green trifoliate leaves free of necrotic flecks or yellowing."],
        [
            "Inoculate seed with Bradyrhizobium japonicum before sowing in new soils.",
            "Rotate annually with cereals like maize or wheat.",
            "Maintain good soil drainage and potassium levels.",
        ],
        ["Maintain cover-crop residue to conserve moisture and soil biodiversity."],
        ["No treatment needed."],
        ["Regional high-yield cyst-nematode and Phytophthora-resistant soybean lines"],
    ),
    "Squash___Powdery_mildew": _entry(
        "Squash / Cucurbit",
        "Squash Powdery Mildew",
        "Fungal",
        "Podosphaera xanthii / Golovinomyces cichoracearum",
        "Moderate",
        "A ubiquitous fungal disease blanketing squash, zucchini, cucumber, and pumpkin leaves in talcum-white dusty growth that weakens plants and shrinks harvests.",
        [
            "Windborne fungal spores survive on overwintering weeds or blow in from warmer regions.",
            "Thrives in dense shaded canopies, warm temperatures, and high humidity—without needing leaf-wetting rain.",
        ],
        [
            "Small pale white dusty spots starting on shaded older leaves and petioles.",
            "Spots merge into a thick chalky coating covering both leaf surfaces.",
            "Leaves turn yellow, dry crisp and brown, leaving fruits vulnerable to sunscald and poor flavor.",
        ],
        [
            "Plant powdery-mildew-resistant (PMR) squash and pumpkin seeds.",
            "Space vines widely and train vertically where possible for sunlight penetration.",
            "Water at the root zone in the morning; avoid crowding beds.",
        ],
        [
            "Diluted milk spray (1 part milk to 9 parts water) sprayed weekly in bright sunlight.",
            "Potassium bicarbonate (1 tbsp/gal + mild soap) or cold-pressed neem oil.",
            "Wettable sulfur (avoid on sulfur-sensitive melons/cucumbers or above 30°C).",
        ],
        [
            "Protectants: Chlorothalonil or Mancozeb on preventative schedules.",
            "Systemics (rotate FRAC groups): Myclobutanil, Quinoxyfen, Cyflufenamid, or Triflumizole.",
        ],
        ["Waltham Butternut (PMR)", "Success PM zucchini", "Dunja F1", "JWS 6823 PMR pumpkin"],
        {"temp_min": 20, "temp_max": 30, "humidity_min": 60, "note": "Warm, humid shaded canopies promote rapid white spore spread."},
    ),
    "Strawberry___Leaf_scorch": _entry(
        "Strawberry",
        "Strawberry Leaf Scorch",
        "Fungal",
        "Diplocarpon earliana",
        "Moderate",
        "A fungal foliar disease producing scattered dark purple blotches that fuse until strawberry leaves look dry and 'scorched' by fire.",
        [
            "Overwinters in dead infected strawberry leaves and petioles.",
            "Splashing spring/autumn rain and prolonged leaf wetness spread spores to new leaves.",
        ],
        [
            "Numerous small dark purple-red irregular spots without white centers (unlike Common Leaf Spot).",
            "Spots coalesce into broad blotches; margins curl upward, turn brown, and dry crisp like scorched paper.",
            "Severe infection weakens crowns, shrinks berries, and lowers winter hardiness.",
        ],
        [
            "Renovate matted rows after harvest by removing old infected foliage and thinning crowded crowns.",
            "Irrigate strictly via drip tape beneath clean straw mulch.",
            "Plant resistant strawberry cultivars with full sun exposure.",
        ],
        [
            "Fixed copper sprays at early spring growth and post-harvest renovation.",
            "Remove and destroy heavily scorched old leaves (do not leave piled inside beds).",
        ],
        [
            "Captan or Thiram protectant sprays during bloom-to-harvest wet windows.",
            "Strobilurins (Azoxystrobin, Pyraclostrobin) rotated with Captan for stubborn outbreaks.",
        ],
        ["Allstar", "Honeoye", "Earliglow", "Jewel", "Albion"],
        {"temp_min": 15, "temp_max": 26, "humidity_min": 75, "note": "Frequent rain splash and cool-to-mild damp canopies."},
    ),
    "Strawberry___healthy": _entry(
        "Strawberry",
        "Healthy Strawberry Foliage",
        "Healthy",
        "None detected",
        "None",
        "Strawberry trifoliate leaves look healthy, turgid, and free from purple leaf-scorch blotches or spotting.",
        ["No disease pathogen detected."],
        ["Clean green scalloped leaflets with vigorous petioles and no margin browning."],
        [
            "Maintain clean straw mulch to keep fruit and leaves off bare soil.",
            "Use drip watering and renovate beds annually after main harvest.",
            "Replace beds every 3–4 years using certified virus-free plugs.",
        ],
        ["Feed lightly with balanced organic berry fertilizer after harvest."],
        ["No treatment needed."],
        ["Albion", "Seascape", "Earliglow", "Allstar"],
    ),
    "Tomato___Bacterial_spot": _entry(
        "Tomato",
        "Tomato Bacterial Spot",
        "Bacterial",
        "Xanthomonas perforans / X. euvesicatoria",
        "High",
        "A fast-spreading bacterial disease affecting tomato leaves, stems, and fruits—creating dark greasy specks, yellowing halos, and severe defoliation in humid weather.",
        [
            "Seed-borne or introduced on infected transplants, volunteer weeds, and contaminated stakes/tools.",
            "Warm rainstorms, high humidity, overhead irrigation, and handling wet plants spread bacteria explosively.",
        ],
        [
            "Small dark brown-black circular/irregular lesions with water-soaked margins and faint yellow halos.",
            "Lesions coalesce into ragged dead patches causing leaves to turn yellow and collapse.",
            "Raised dark scabby blisters on green and red tomato fruits.",
        ],
        [
            "Start with certified disease-free seed (or hot-water treat seed at 50°C for 25 min).",
            "Stake and prune lower suckers up to 30 cm off the ground; apply thick straw mulch.",
            "Use drip irrigation only and rotate out of Solanaceae for 2–3 years.",
        ],
        [
            "Fixed copper octanoate/hydroxide tank-mixed with biological Bacillus amyloliquefaciens (Double Nickel/Serenade).",
            "Immediately remove infected bottom leaves and sanitize pruning shears in 70% alcohol between plants.",
        ],
        [
            "Copper hydroxide + Mancozeb combined protectant sprays (helps overcome copper-tolerant strains).",
            "Acibenzolar-S-methyl (Actigard) plant immunity booster in commercial IPM schedules.",
        ],
        ["Solar Fire", "BHN 589 (moderate)", "Florida 47", "Plum Regal", "Mountain Merit"],
        {"temp_min": 24, "temp_max": 32, "humidity_min": 78, "note": "Warm, humid rainstorms and leaf-to-leaf splash spread bacteria fast."},
    ),
    "Tomato___Early_blight": _entry(
        "Tomato",
        "Tomato Early Blight",
        "Fungal",
        "Alternaria solani / A. tomatophila",
        "High",
        "One of the most frequent fungal diseases of tomatoes, recognizable by dark brown 'bullseye' concentric-ring lesions starting on the lowest, oldest leaves.",
        [
            "Overwinters on tomato residue, garden stakes, and soil surface; splashes upward during rain or watering.",
            "Warm humid mornings followed by dry afternoons and fruit-load nutrient stress fuel rapid spread.",
        ],
        [
            "Dark brown circular spots (6–12 mm) displaying concentric target-like rings on lower older leaves.",
            "Leaves surrounding lesions turn bright yellow and drop, gradually defoliating the plant upward.",
            "Sunken leathery dark rot near the stem end of ripening tomato fruit.",
        ],
        [
            "Mulch heavily beneath tomatoes to block soil-borne fungal spores from splashing up.",
            "Prune lower leaves touching the soil and stake plants for generous air circulation.",
            "Rotate tomato beds every 3 years and dispose of fallen diseased foliage (do not compost).",
        ],
        [
            "Copper octanoate, potassium bicarbonate, or Bacillus subtilis bio-fungicide sprayed every 7–10 days.",
            "Remove affected lower leaves early and sanitize shears after each plant.",
        ],
        [
            "Protectants: Chlorothalonil or Mancozeb applied preventatively before wet periods.",
            "Targeted fungicides: Azoxystrobin (FRAC 11), Boscalid (FRAC 7), or Difenoconazole (FRAC 3) in rotation.",
        ],
        ["Mountain Merit", "Iron Lady", "Defiant PhR", "Legend", "Plum Regal"],
        {"temp_min": 22, "temp_max": 30, "humidity_min": 70, "note": "Warm humid nights with heavy dew and aging lower foliage."},
    ),
    "Tomato___Late_blight": _entry(
        "Tomato",
        "Tomato Late Blight",
        "Oomycete",
        "Phytophthora infestans",
        "Critical",
        "A rapidly destructive water-mold pathogen that spreads explosively across cool, wet gardens—turning entire tomato vines black within days.",
        [
            "Carried on windborne spores from infected potato/tomato gardens or infected transplants.",
            "Cool-to-mild temperatures combined with fog, rain, and >85% humidity trigger rapid sporulation.",
        ],
        [
            "Broad greasy olive-green to dark brown water-soaked blotches spreading fast across leaf margins.",
            "White downy spore fringe on leaf undersides around lesion edges during humid mornings.",
            "Firm dark brown-black stem lesions and greasy blotchy decay on green and ripe tomatoes.",
        ],
        [
            "Plant proven late-blight-resistant tomato cultivars (Ph-2 / Ph-3 genes).",
            "Space plants widely, shelter under high-tunnel/rain cover where feasible, and never overhead water.",
            "Inspect tomato and nearby potato foliage weekly during cool, cloudy, wet spells.",
        ],
        [
            "Preventative fixed copper sprays applied strictly ahead of rain events (curative effect is very limited).",
            "Immediately bag and trash heavily infected plants in sealed plastic—NEVER compost Late Blight tissue.",
        ],
        [
            "Targeted oomycete fungicides: Mandipropamid (Revus), Cymoxanil, Fluopicolide, or Oxathiapiprolin.",
            "Protectants: Chlorothalonil or Mancozeb rotated with systemic FRAC 40/49 actives.",
        ],
        ["Iron Lady (Ph-2 + Ph-3)", "Mountain Magic", "Defiant PhR", "Matt's Wild Cherry", "Plum Regal"],
        {"temp_min": 12, "temp_max": 22, "humidity_min": 85, "note": "CRITICAL OUTBREAK RISK in cool, overcast, wet weather (>85% RH)."},
    ),
    "Tomato___Leaf_Mold": _entry(
        "Tomato",
        "Tomato Leaf Mold",
        "Fungal",
        "Passalora fulva (Cladosporium fulvum)",
        "Moderate",
        "A classic high-humidity greenhouse and high-tunnel fungal disease forming pale yellow patches on top of leaves and olive-brown velvety mold underneath.",
        [
            "Spores survive on greenhouse structures, twine, stakes, and crop debris for months.",
            "Persistent relative humidity above 85% with stagnant air and warm temps drives severe outbreaks.",
        ],
        [
            "Pale greenish-yellow spots on the upper leaf surface with indistinct margins.",
            "Matching dense olive-green to purplish-brown velvety mold coating the leaf underside.",
            "Leaves curl, turn brown, wither, and drop—reducing blossom set and fruit size.",
        ],
        [
            "Ventilate greenhouses aggressively; use circulation fans and keep humidity below 75%.",
            "Space plants generously and water strictly at the base early in the morning.",
            "Sanitize greenhouse surfaces and remove all old vine debris after harvest.",
        ],
        [
            "Improve airflow first (most effective single lever), then apply sulfur or copper-based organic sprays.",
            "Prune lower leaves beneath the lowest ripening fruit cluster to open air channels.",
        ],
        [
            "Chlorothalonil or Mancozeb protectants for preventative control.",
            "Difenoconazole, Azoxystrobin, or Cyprodinil+Fludioxonil (rotate FRAC groups carefully).",
        ],
        ["Bigdena", "Geronimo", "Mountain Fresh Plus", "Trust", "Cf-gene resistant greenhouse hybrids"],
        {"temp_min": 21, "temp_max": 27, "humidity_min": 82, "note": "High humidity (>82%) and stagnant air in tunnels/greenhouses."},
    ),
    "Tomato___Septoria_leaf_spot": _entry(
        "Tomato",
        "Tomato Septoria Leaf Spot",
        "Fungal",
        "Septoria lycopersici",
        "High",
        "A prolific fungal foliar disease causing dozens of small circular gray-centered spots peppered with tiny black dots, stripping tomato plants from the bottom up.",
        [
            "Overwinters on dead tomato stems, weeds (horsenettle, black nightshade), and garden stakes.",
            "Splashing water and warm-to-moderate rainy spells rapidly bounce spores up the canopy.",
        ],
        [
            "Clusters of small circular spots (2–5 mm) with dark brown edges and pale gray/tan centers.",
            "Tiny pinhead-sized black fruiting specks (pycnidia) visible inside the gray centers under close inspection.",
            "Rapid yellowing and defoliation of lower and middle leaves; fruit usually unaffected except for sunscald.",
        ],
        [
            "Strip bottom leaves up to 30 cm and lay a thick clean straw/plastic mulch barrier.",
            "Control solanaceous weeds around the plot and sanitize reusable cages/stakes.",
            "Practice a 3-year crop rotation and always use drip irrigation.",
        ],
        [
            "Fixed copper soap or Bacillus subtilis bio-fungicide applied every 7 days after wet weather.",
            "Prune out spotted lower leaflets early while leaves are completely dry.",
        ],
        [
            "Chlorothalonil or Mancozeb applied on a 7–10 day schedule during prolonged wet periods.",
            "Azoxystrobin (FRAC 11) or Difenoconazole (FRAC 3) rotated to delay fungicide resistance.",
        ],
        ["Iron Lady (tolerance)", "Defiant PhR", "Mountain Merit", "Plum Regal"],
        {"temp_min": 20, "temp_max": 26, "humidity_min": 75, "note": "Extended warm rainy weather with heavy soil splash."},
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite": _entry(
        "Tomato",
        "Two-Spotted Spider Mite Damage",
        "Pest/Mite",
        "Tetranychus urticae",
        "Moderate",
        "A sap-sucking arachnid pest thriving in hot, dry, dusty conditions—creating fine yellow stippling across leaves and silky webbing between leaflets.",
        [
            "Hot, dry, dusty weather accelerates mite reproduction from egg to adult in under 7 days.",
            "Overuse of broad-spectrum insecticides kills natural predatory mites, triggering flare-ups.",
        ],
        [
            "Fine pale yellow or bronze pinpoint stippling across upper leaf surfaces.",
            "Tiny moving red/pale-green dots (often with two dark flank spots) on leaf undersides.",
            "Delicate silky webbing draped between leaflets and flower trusses during heavy infestation.",
        ],
        [
            "Keep plants evenly watered (drought-stressed dusty plants attract mites fastest).",
            "Wash undersides of leaves periodically with a firm stream of plain water.",
            "Avoid unnecessary broad-spectrum pyrethroid sprays that wipe out beneficial predators.",
        ],
        [
            "Release predatory mites (Phytoseiulus persimilis or Neoseiulus californicus).",
            "Spray insecticidal soap, cold-pressed neem oil, or horticultural oil coating leaf undersides every 5–7 days.",
        ],
        [
            "Targeted miticides (rotate modes of action): Abamectin, Bifenazate, Spiromesifen, or Hexythiazox.",
            "Ensure thorough underside coverage; always observe pollinator safety and PHI labels.",
        ],
        ["Wild-type trichome-rich tolerant lines", "Vigorous well-irrigated determinate/indeterminate hybrids"],
        {"temp_min": 27, "temp_max": 38, "humidity_min": 20, "note": "Hot, dry, dusty weather causes explosive mite flare-ups."},
    ),
    "Tomato___Target_Spot": _entry(
        "Tomato",
        "Tomato Target Spot",
        "Fungal",
        "Corynespora cassiicola",
        "Moderate",
        "A warm-climate fungal blight causing dark circular target-like leaf spots and deep cracked lesions on green and ripening tomato fruit.",
        [
            "Overwinters in crop debris across tropical and subtropical growing zones.",
            "Warm, humid weather, long leaf-wetness periods, and dense canopies drive aggressive spread.",
        ],
        [
            "Small pinpoint flecks growing into large dark brown lesions with subtle concentric rings (resembles Early Blight).",
            "Lesions often develop tan centers that split or drop out as small perforations.",
            "Deep sunken brown spots on fruit that may rot rapidly from secondary bacteria.",
        ],
        [
            "Remove crop debris promptly after harvest and rotate away from tomato/cucumber/bean for 2 years.",
            "Increase plant spacing and prune inner suckers for rapid morning leaf drying.",
        ],
        [
            "Copper hydroxide or Bacillus amyloliquefaciens sprays applied preventatively during warm wet weeks.",
            "Strip heavily spotted lower foliage while leaves are dry.",
        ],
        [
            "Chlorothalonil or Mancozeb protectants rotated with Fluxapyroxad, Azoxystrobin, or Boscalid.",
            "Watch for resistance to single-site FRAC 11/7 fungicides; always tank-mix or rotate.",
        ],
        ["No fully immune cultivars; maintain vigorous open-canopy staked hybrids."],
        {"temp_min": 22, "temp_max": 32, "humidity_min": 80, "note": "Warm, humid tropical/subtropical rain periods."},
    ),
    "Tomato___Yellow_Leaf_Curl_Virus": _entry(
        "Tomato",
        "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "Viral",
        "Begomovirus (TYLCV — transmitted by Whitefly)",
        "Critical",
        "An aggressive geminivirus transmitted by the silverleaf whitefly (Bemisia tabaci), stunting tomato plants with severely cupped yellow leaves and near-zero fruit set.",
        [
            "Transmitted strictly by feeding whiteflies (Bemisia tabaci)—NOT by touching plants or seed.",
            "Warm, dry weather boosts whitefly populations moving from nearby weeds and ornamentals.",
        ],
        [
            "Upward cupping and curling of young leaflet margins with bright yellow chlorotic rims.",
            "Dramatic plant stunting ('bushy dwarf' look) with shortened internodes.",
            "Blossoms drop prematurely, leaving severely reduced or absent fruit clusters.",
        ],
        [
            "Plant TYLCV-resistant tomato hybrids (carrying Ty-1 / Ty-3 genes).",
            "Use fine insect-exclusion netting (50-mesh) on seedling nurseries and high tunnels.",
            "Hang yellow sticky traps around beds for early whitefly detection and remove weed reservoirs.",
        ],
        [
            "No organic cure exists for viral DNA inside plants—immediately bag and remove infected young plants.",
            "Control whitefly vectors using neem oil, insecticidal soap, reflective silver mulch, and Encarsia formosa wasps.",
        ],
        [
            "No chemical cures a viral infection directly.",
            "Prevent spread by managing whitefly vectors with rotated insecticides (e.g., Cyantraniliprole, Pyriproxyfen, or Spiromesifen).",
        ],
        ["Tygress", "BHN 968", "Security 28", "Shanty", "Arkha Rakshak (Ty-resistant)"],
        {"temp_min": 24, "temp_max": 36, "humidity_min": 35, "note": "Hot, dry weather accelerates whitefly vector migration."},
    ),
    "Tomato___mosaic_virus": _entry(
        "Tomato",
        "Tomato Mosaic Virus (ToMV)",
        "Viral",
        "Tobamovirus (ToMV)",
        "High",
        "A remarkably stable, contact-transmitted virus causing light-and-dark green mottled 'mosaic' patterns, distorted fern-like leaves, and reduced fruit quality.",
        [
            "Spreads mechanically through hands, pruning shears, stakes, contaminated seeds, and tobacco products.",
            "Remains infectious inside dry plant debris and soil for months to years.",
        ],
        [
            "Alternating pale yellow-green and dark-green mosaic mottling across young leaflets.",
            "Leaves appear crinkled, narrow, stunted, or strap-like ('shoestring' distortion).",
            "Uneven ripening, internal browning, and mottled discoloration on tomato fruit.",
        ],
        [
            "Choose certified ToMV/TMV-resistant hybrids (Tm-2² resistance gene).",
            "Wash hands thoroughly with soap and skim milk (denatures tobamovirus!) before handling plants.",
            "Sanitize pruning tools frequently using 20% non-fat dry milk solution or trisodium phosphate.",
        ],
        [
            "No biological cure reverses viral infection—uproot and destroy symptomatic plants early in sealed bags.",
            "Avoid using tobacco near tomato beds and rotate out of Solanaceae for 2–3 years.",
        ],
        [
            "No chemical spray cures plant viruses. Focus strictly on sanitation and certified resistant seed.",
        ],
        ["Celebrity", "Big Beef", "Sun Gold", "Mountain Fresh Plus", "Tm-2² resistant F1 hybrids"],
        {"temp_min": 18, "temp_max": 30, "humidity_min": 30, "note": "Spreads mechanically in any weather via tools, hands, and seeds."},
    ),
    "Tomato___healthy": _entry(
        "Tomato",
        "Healthy Tomato Foliage",
        "Healthy",
        "None detected",
        "None",
        "Tomato leaflets display rich, uniform green pigmentation with zero evidence of fungal blight, bacterial speck/spot, mold, or viral curling.",
        ["No disease pathogen detected in the submitted image."],
        ["Vibrant green compound leaves, firm stems, balanced leaflet margins with no lesions or stippling."],
        [
            "Maintain consistent drip irrigation and clean straw mulch to keep leaves dry.",
            "Prune lower suckers to 30 cm off the soil for airflow.",
            "Scout lower leaves weekly, especially ahead of humid or rainy periods.",
        ],
        ["Apply compost tea or calcium-rich organic top-dressing during fruit set."],
        ["No chemical treatment required."],
        ["Iron Lady", "Mountain Merit", "Celebrity", "Big Beef", "Sungold"],
    ),
}


# Exact mapping from the ONNX model's `config.json` human-readable id2label strings
# to our canonical PlantVillage keys inside DISEASE_DB.
MODEL_LABEL_TO_KEY: dict[str, str] = {
    "Apple Scab": "Apple___Apple_scab",
    "Apple with Black Rot": "Apple___Black_rot",
    "Cedar Apple Rust": "Apple___Cedar_apple_rust",
    "Healthy Apple": "Apple___healthy",
    "Healthy Blueberry Plant": "Blueberry___healthy",
    "Cherry with Powdery Mildew": "Cherry_(including_sour)___Powdery_mildew",
    "Healthy Cherry Plant": "Cherry_(including_sour)___healthy",
    "Corn (Maize) with Cercospora and Gray Leaf Spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn (Maize) with Common Rust": "Corn_(maize)___Common_rust_",
    "Corn (Maize) with Northern Leaf Blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Healthy Corn (Maize) Plant": "Corn_(maize)___healthy",
    "Grape with Black Rot": "Grape___Black_rot",
    "Grape with Esca (Black Measles)": "Grape___Esca_(Black_Measles)",
    "Grape with Isariopsis Leaf Spot": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Healthy Grape Plant": "Grape___healthy",
    "Orange with Citrus Greening": "Orange___Haunglongbing_(Citrus_greening)",
    "Peach with Bacterial Spot": "Peach___Bacterial_spot",
    "Healthy Peach Plant": "Peach___healthy",
    "Bell Pepper with Bacterial Spot": "Pepper,_bell___Bacterial_spot",
    "Healthy Bell Pepper Plant": "Pepper,_bell___healthy",
    "Potato with Early Blight": "Potato___Early_blight",
    "Potato with Late Blight": "Potato___Late_blight",
    "Healthy Potato Plant": "Potato___healthy",
    "Healthy Raspberry Plant": "Raspberry___healthy",
    "Healthy Soybean Plant": "Soybean___healthy",
    "Squash with Powdery Mildew": "Squash___Powdery_mildew",
    "Strawberry with Leaf Scorch": "Strawberry___Leaf_scorch",
    "Healthy Strawberry Plant": "Strawberry___healthy",
    "Tomato with Bacterial Spot": "Tomato___Bacterial_spot",
    "Tomato with Early Blight": "Tomato___Early_blight",
    "Tomato with Late Blight": "Tomato___Late_blight",
    "Tomato with Leaf Mold": "Tomato___Leaf_Mold",
    "Tomato with Septoria Leaf Spot": "Tomato___Septoria_leaf_spot",
    "Tomato with Spider Mites or Two-spotted Spider Mite": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato with Target Spot": "Tomato___Target_Spot",
    "Tomato Yellow Leaf Curl Virus": "Tomato___Yellow_Leaf_Curl_Virus",
    "Tomato Mosaic Virus": "Tomato___mosaic_virus",
    "Healthy Tomato Plant": "Tomato___healthy",
}


def resolve_disease_key(label: str) -> str:
    if label in DISEASE_DB:
        return label
    if label in MODEL_LABEL_TO_KEY:
        return MODEL_LABEL_TO_KEY[label]
    # Case-insensitive fallback check
    low = label.strip().lower()
    for m_lbl, k in MODEL_LABEL_TO_KEY.items():
        if m_lbl.lower() == low:
            return k
    for k in DISEASE_DB:
        if k.lower() == low:
            return k
    return label


def get_disease_info(label_key: str) -> dict[str, Any]:
    canonical = resolve_disease_key(label_key)
    if canonical in DISEASE_DB:
        return {"label_key": canonical, **DISEASE_DB[canonical]}

    # Graceful fallback for any unexpected label string
    parts = label_key.split("___")
    crop = parts[0].replace("_", " ").strip()
    disease = (parts[1] if len(parts) > 1 else "Unknown condition").replace("_", " ").strip()
    is_healthy = "healthy" in disease.lower()
    return {
        "label_key": label_key,
        "crop_name": crop,
        "disease_name": disease,
        "pathogen_type": "Healthy" if is_healthy else "Fungal",
        "scientific_name": "Pending lab confirmation",
        "severity": "None" if is_healthy else "Moderate",
        "is_healthy": is_healthy,
        "summary": f"Detected {disease} on {crop}. Consult local agricultural extension diagnostics for confirmation.",
        "causes": ["Environmental stress or pathogen pressure."],
        "symptoms": ["Visible foliar discoloration or lesions matching predicted class."],
        "prevention": ["Maintain crop rotation, airflow, and clean drip irrigation."],
        "treatments_organic": ["Use copper- or Bacillus-based protectants only after confirming pathogen type."],
        "treatments_chemical": ["Consult local registered fungicide/bactericide guidelines."],
        "resistant_varieties": ["Select certified disease-resistant regional cultivars."],
        "favorable_weather": None,
    }


def list_all_diseases(
    *,
    pathogen_type: str | None = None,
    crop: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    items = []
    for key, info in DISEASE_DB.items():
        if pathogen_type and pathogen_type.lower() != "all":
            if info["pathogen_type"].lower() != pathogen_type.lower():
                continue
        if crop and crop.lower() != "all":
            if crop.lower() not in info["crop_name"].lower():
                continue
        if search:
            q = search.strip().lower()
            hay = " ".join(
                [
                    info["crop_name"],
                    info["disease_name"],
                    info["scientific_name"],
                    info["pathogen_type"],
                    info["summary"],
                ]
            ).lower()
            if q not in hay:
                continue
        items.append({"label_key": key, **info})
    return items


def list_unique_crops() -> list[str]:
    return sorted({info["crop_name"] for info in DISEASE_DB.values()})
