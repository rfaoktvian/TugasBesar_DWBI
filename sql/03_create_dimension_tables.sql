
USE oulad_dwbi;

-- 1. Dimension Student
CREATE TABLE IF NOT EXISTS dim_student (
    student_key INT AUTO_INCREMENT PRIMARY KEY,
    id_student INT NOT NULL,
    gender VARCHAR(10),
    region VARCHAR(100),
    highest_education VARCHAR(100),
    imd_band VARCHAR(30),
    age_band VARCHAR(30),
    disability VARCHAR(5),
    UNIQUE KEY uq_student (id_student)
) ENGINE=InnoDB;


-- 2. Dimension Module Presentation
CREATE TABLE IF NOT EXISTS dim_module_presentation (
    module_presentation_key INT AUTO_INCREMENT PRIMARY KEY,
    code_module VARCHAR(10) NOT NULL,
    code_presentation VARCHAR(10) NOT NULL,
    module_presentation_length INT,
    UNIQUE KEY uq_module_presentation
        (code_module, code_presentation)
) ENGINE=InnoDB;


-- 3. Dimension Outcome
CREATE TABLE IF NOT EXISTS dim_outcome (
    outcome_key INT AUTO_INCREMENT PRIMARY KEY,
    final_result VARCHAR(30) NOT NULL,
    outcome_category VARCHAR(30),
    UNIQUE KEY uq_final_result (final_result)
) ENGINE=InnoDB;


-- 4. Dimension Academic Time
CREATE TABLE IF NOT EXISTS dim_academic_time (
    academic_time_key INT AUTO_INCREMENT PRIMARY KEY,
    day_number INT NOT NULL,
    week_number INT,
    academic_period VARCHAR(30),
    period_category VARCHAR(30),
    UNIQUE KEY uq_day_number (day_number)
) ENGINE=InnoDB;
