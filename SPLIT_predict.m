function [labels,scores] = SPLIT_predict(model,X)
%SPLIT_PREDICT Classify aligned examples using a fitted SPLIT_select model.
% X contains one matrix per original view. Both outputs have one row per
% example and one column per task. Use the continuous scores for AUC.
Z = split_map(X,model.map);
scores = bsxfun(@plus,([Z{:}]/numel(Z))*model.theta,model.offset);
labels = 2*double(bsxfun(@ge,scores,model.threshold))-1;
end
