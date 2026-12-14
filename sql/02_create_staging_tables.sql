
USE oulad_dwbi;

-- 1. Courses
CREATE TABLE IF NOT EXISTS stg_courses (
    code_module VARCHAR(10),
    code_presentation VARCHAR(10),
    module_presentation_length INT
) ENGINE=InnoDB;

-- 2. Student Information
CREATE TABLE IF NOT EXISTS stg_student_info (
    code_module VARCHAR(10),
    code_presentation VARCHAR(10),
    id_student INT,
    gender CHAR(1),
    region VARCHAR(100),
    highest_education VARCHAR(100),
    imd_band VARCHAR(30),
    age_band VARCHAR(30),
    num_of_prev_attempts INT,
    studied_credits INT,
    disability CHAR(1),
    final_result VARCHAR(30)
) ENGINE=InnoDB;

-- 3. Student Registration
CREATE TABLE IF NOT EXISTS stg_student_registration (
    code_module VARCHAR(10),
    code_presentation VARCHAR(10),
    id_student INT,
    date_registration INT,
    date_unregistration INT
) ENGINE=InnoDB;

-- 4. Assessments
CREATE TABLE IF NOT EXISTS stg_assessments (
    code_module VARCHAR(10),
    code_presentation VARCHAR(10),
    id_assessment INT,
    assessment_type VARCHAR(50),
    date INT,
    weight DECIMAL(8,2)
) ENGINE=InnoDB;

-- 5. Student Assessment
CREATE TABLE IF NOT EXISTS stg_student_assessment (
    id_assessment INT,
    id_student INT,
    date_submitted INT,
    is_banked TINYINT,
    score DECIMAL(8,2)
) ENGINE=InnoDB;

-- 6. VLE
CREATE TABLE IF NOT EXISTS stg_vle (
    id_site INT,
    code_module VARCHAR(10),
    code_presentation VARCHAR(10),
    activity_type VARCHAR(100),
    week_from INT,
    week_to INT
) ENGINE=InnoDB;

-- 7. Student VLE
CREATE TABLE IF NOT EXISTS stg_student_vle (
    code_module VARCHAR(10),
    code_presentation VARCHAR(10),
    id_student INT,
    id_site INT,
    date INT,
    sum_click INT
) ENGINE=InnoDB;
