
USE oulad_dwbi;

-- =========================================
-- 1. FACT STUDENT PERFORMANCE
-- Grain: Student x Module x Presentation
-- =========================================

CREATE TABLE IF NOT EXISTS fact_student_performance (
    student_key INT NOT NULL,
    module_presentation_key INT NOT NULL,
    outcome_key INT NOT NULL,

    total_clicks BIGINT DEFAULT 0,
    active_days INT DEFAULT 0,
    active_vle_sites INT DEFAULT 0,

    assessment_count INT DEFAULT 0,
    scored_assessment_count INT DEFAULT 0,
    avg_assessment_score DECIMAL(6,2),
    late_submission_count INT DEFAULT 0,

    num_prev_attempts INT DEFAULT 0,
    studied_credits INT DEFAULT 0,

    PRIMARY KEY (student_key, module_presentation_key),

    CONSTRAINT fk_performance_student
        FOREIGN KEY (student_key)
        REFERENCES dim_student(student_key),

    CONSTRAINT fk_performance_module
        FOREIGN KEY (module_presentation_key)
        REFERENCES dim_module_presentation(module_presentation_key),

    CONSTRAINT fk_performance_outcome
        FOREIGN KEY (outcome_key)
        REFERENCES dim_outcome(outcome_key),

    INDEX idx_performance_outcome (outcome_key)
) ENGINE=InnoDB;


-- =========================================
-- 2. FACT STUDENT ENGAGEMENT
-- Grain: Student x Module x Presentation x Day
-- =========================================

CREATE TABLE IF NOT EXISTS fact_student_engagement (
    student_key INT NOT NULL,
    module_presentation_key INT NOT NULL,
    academic_time_key INT NOT NULL,
    outcome_key INT NOT NULL,

    total_clicks BIGINT DEFAULT 0,
    active_vle_sites INT DEFAULT 0,

    PRIMARY KEY (
        student_key,
        module_presentation_key,
        academic_time_key
    ),

    CONSTRAINT fk_engagement_student
        FOREIGN KEY (student_key)
        REFERENCES dim_student(student_key),

    CONSTRAINT fk_engagement_module
        FOREIGN KEY (module_presentation_key)
        REFERENCES dim_module_presentation(module_presentation_key),

    CONSTRAINT fk_engagement_time
        FOREIGN KEY (academic_time_key)
        REFERENCES dim_academic_time(academic_time_key),

    CONSTRAINT fk_engagement_outcome
        FOREIGN KEY (outcome_key)
        REFERENCES dim_outcome(outcome_key),

    INDEX idx_engagement_outcome (outcome_key)
) ENGINE=InnoDB;
